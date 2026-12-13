#!/usr/bin/env python3
"""Real Multiplex Spatial Proteomics Pixel-Image Benchmark:
Official Pretrained VirTues-SP32 (Nature 2026, 42.45M) vs. Compact Low-Rank SpatialCL-KD-Img (~4.1M).

Real multi-channel human cancer datasets (ZERO synthetic data):
  1. Bodenmiller 4-Cancer IMC (Zenodo 7624451): 14 ROIs (40x600x600, 38 canonical proteins)
     across SCCHN (Patient1), BCC (Patient2), NSCLC (Patient3), and CRC (Patient4).
  2. VirTues / Cords et al. IMC Breast Cancer (40x697x597 + DeepCell cell mask + 2,185
     ground-truth labeled cells across 6 cell types) -- PERMANENTLY HELD OUT ZERO-SHOT.
  3. MCMICRO exemplar-001 Optical Fluorescence CycIF Lung Adenocarcinoma (1080x1280,
     8 canonical proteins) -- UNSEEN OPTICAL IMAGING PLATFORM & PANEL.

Runs two complete benchmarks + generates publication-ready 300-DPI visual inpainting figure:
  - Experiment 1: Teacher-to-Student Compression & Low-Rank SVD Subspace Distillation
                  from Official VirTues-SP32 (42.45M) -> SpatialCL-KD-Img (~4.1M, ~10x smaller).
  - Experiment 2: 3-Stage Continual Zero-Replay Cross-Platform Multiplex Image Learning
                  (Stage 1: IMC SCCHN+BCC -> Stage 2: IMC NSCLC+CRC -> Stage 3: CycIF Lung).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.distillation.losses import LowRankSubspaceKDLoss
from spatial_kd.imaging.model import SpatialCLKDImageModel


# ---------------------------------------------------------------------------
# Exact PyTorch SDPA backend for VirTues flash_attn_varlen_qkvpacked_func
# ---------------------------------------------------------------------------
def install_sdpa_flash_shim() -> None:
    def sdpa_varlen_qkvpacked(qkv, cu_seqlens, max_seqlen, dropout_p=0.0, **kwargs):
        lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        if len(lens) > 0 and all(l == lens[0] for l in lens):
            B, L = len(lens), lens[0]
            _, _, H, D = qkv.shape
            x = qkv.view(B, L, 3, H, D)
            out = F.scaled_dot_product_attention(
                x[:, :, 0].transpose(1, 2),
                x[:, :, 1].transpose(1, 2),
                x[:, :, 2].transpose(1, 2),
                dropout_p=dropout_p,
            )
            return out.transpose(1, 2).reshape(B * L, H, D)
        outs = []
        for s, e in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
            x = qkv[s:e]
            o = (
                F.scaled_dot_product_attention(
                    x[:, 0].transpose(0, 1).unsqueeze(0),
                    x[:, 1].transpose(0, 1).unsqueeze(0),
                    x[:, 2].transpose(0, 1).unsqueeze(0),
                    dropout_p=dropout_p,
                )
                .squeeze(0)
                .transpose(0, 1)
            )
            outs.append(o)
        return torch.cat(outs, dim=0)

    fa = types.ModuleType("flash_attn")
    fai = types.ModuleType("flash_attn.flash_attn_interface")
    fai.flash_attn_varlen_qkvpacked_func = sdpa_varlen_qkvpacked
    sys.modules["flash_attn"] = fa
    sys.modules["flash_attn.flash_attn_interface"] = fai


BODENMILLER_TO_CANON: dict[str, str] = {
    "MPO": "MPO",
    "HistoneH3": "H3",
    "SMA": "SMA",
    "CD16": "CD16",
    "CD38": "CD38",
    "HLADR": "HLADR",
    "CD27": "CD27",
    "CD15": "CD15",
    "CD45RA": "CD45RA",
    "CD163": "CD163",
    "B2M": "B2M",
    "CD20": "CD20",
    "CD68": "CD68",
    "Ido1": "IDO1",
    "CD3": "CD3",
    "LAG3 / LAG33": "LAG3",
    "CD11c": "CD11C",
    "PD1": "PD1",
    "PDGFRb": "PDGFRB",
    "CD7": "CD7",
    "GrzB": "GZMB",
    "PDL1": "PDL1",
    "TCF7": "TCF7",
    "CD45RO": "CD45RO",
    "FOXP3": "FOXP3",
    "ICOS": "ICOS",
    "CD8a": "CD8A",
    "CarbonicAnhydrase": "CA9",
    "CD33": "CD33",
    "Ki67": "KI67",
    "VISTA": "VISTA",
    "CD40": "CD40",
    "CD4": "CD4",
    "CD14": "CD14",
    "Ecad": "ECAD",
    "CD303": "CD303",
    "CD206": "CD206",
    "cleavedPARP": "CPARP",
}

CYCIF_TO_CANON: dict[str, str] = {
    "CD57": "CD57",
    "CD45": "CD45",
    "CD11B": "CD11B",
    "SMA": "SMA",
    "CD16": "CD16",
    "ECAD": "ECAD",
    "FOXP3": "FOXP3",
    "NCAM": "CD56",
}


def standardize_multiplex_stack(img: np.ndarray) -> np.ndarray:
    """VirTues-style quantile clipping (99%) + log1p + per-channel z-score."""
    out = np.empty_like(img, dtype=np.float32)
    for c in range(img.shape[0]):
        ch = np.maximum(img[c].astype(np.float32), 0.0)
        q99 = float(np.quantile(ch, 0.99))
        if q99 > 0:
            ch = np.clip(ch, 0.0, q99)
        ch = np.log1p(ch)
        mu = float(ch.mean())
        sd = float(ch.std()) + 1e-5
        out[c] = (ch - mu) / sd
    return np.clip(out, -4.0, 6.0)


def extract_crops(img: np.ndarray, crop_size: int = 128, stride: int = 96) -> np.ndarray:
    """Tile [C, H, W] image into [N, C, crop_size, crop_size] crops."""
    _, H, W = img.shape
    ys = list(range(0, max(1, H - crop_size + 1), stride))
    xs = list(range(0, max(1, W - crop_size + 1), stride))
    if ys[-1] + crop_size < H:
        ys.append(H - crop_size)
    if xs[-1] + crop_size < W:
        xs.append(W - crop_size)
    crops = [img[:, y : y + crop_size, x : x + crop_size] for y in ys for x in xs]
    return np.stack(crops, axis=0).astype(np.float32)


def pearson_r_np(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def ssim_2d_np(a: np.ndarray, b: np.ndarray) -> float:
    """Global structural similarity (SSIM) on standardized 2D staining maps."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    dr = max(float(max(a.max(), b.max()) - min(a.min(), b.min())), 1e-3)
    c1 = (0.01 * dr) ** 2
    c2 = (0.03 * dr) ** 2
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - mu_a) * (b - mu_b)).mean()
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2)))


def load_all_multiplex_image_cohorts(
    bodenmiller_dir: Path,
    cycif_dir: Path,
    virtues_root: Path,
    esm2_cache_path: Path,
) -> dict[str, Any]:
    """Load all 3 real multi-channel multiplex cancer image cohorts + unified ESM-2 embeddings."""
    esm_npz = np.load(esm2_cache_path, allow_pickle=False)
    esm_dict = {k: esm_npz[k].astype(np.float32) for k in esm_npz.files}

    # 1. Bodenmiller 4-cancer IMC (Zenodo 7624451): 14 ROIs x 38 proteins
    panel = pd.read_csv(bodenmiller_dir / "panel.csv")
    keep_idx, bm_names = [], []
    for idx, row in panel.iterrows():
        raw_name = str(row["name"]).strip()
        if raw_name in BODENMILLER_TO_CANON:
            keep_idx.append(int(idx))
            bm_names.append(BODENMILLER_TO_CANON[raw_name])
    bm_esm = np.stack([esm_dict[m] for m in bm_names], axis=0)  # [38, 640]

    bm_by_patient: dict[str, list[np.ndarray]] = {"Patient1": [], "Patient2": [], "Patient3": [], "Patient4": []}
    for tif in sorted((bodenmiller_dir / "img").rglob("*.tiff")):
        pat = tif.name.split("_")[0]
        if pat not in bm_by_patient:
            continue
        arr = tifffile.imread(tif)[keep_idx]  # [38, 600, 600]
        bm_by_patient[pat].append(standardize_multiplex_stack(arr))

    # 2. MCMICRO exemplar-001 CycIF Lung Adenocarcinoma (1080x1280, 8 canonical proteins)
    m_df = pd.read_csv(cycif_dir / "markers.csv")
    cycle_imgs = {}
    for cyc in sorted(m_df["cycle_number"].unique()):
        p = cycif_dir / "raw" / f"exemplar-001-cycle-{int(cyc):02d}.ome.tiff"
        cycle_imgs[int(cyc)] = tifffile.imread(p)  # [4, 1080, 1280]
    cycif_chs, cycif_names = [], []
    for cyc in sorted(cycle_imgs.keys()):
        sub = m_df[m_df["cycle_number"] == cyc].reset_index(drop=True)
        for ch_i, row in sub.iterrows():
            mk = str(row["marker_name"]).strip()
            if mk in CYCIF_TO_CANON:
                cycif_chs.append(cycle_imgs[cyc][ch_i])
                cycif_names.append(CYCIF_TO_CANON[mk])
    cycif_stack = standardize_multiplex_stack(np.stack(cycif_chs, axis=0))  # [8, 1080, 1280]
    cycif_esm = np.stack([esm_dict[m] for m in cycif_names], axis=0)  # [8, 640]
    # Strict spatial split (left half train, right half val, 32px buffer)
    cycif_train = extract_crops(cycif_stack[:, :, :624], crop_size=128, stride=96)
    cycif_val = extract_crops(cycif_stack[:, :, 656:], crop_size=128, stride=112)

    # 3. Permanently untouched Zero-Shot IMC Breast Cancer (VirTues / Cords et al. 2024)
    from omegaconf import OmegaConf
    from spora_io import MultiplexImagingDataset
    from virtues.utils.utils import load_marker_embedding_dict, load_marker_embeddings

    emb_dir = virtues_root / "assets/example_dataset/marker_embeddings"
    v_me = load_marker_embeddings(str(emb_dir)).float()  # [40, 640], norm ~6.4
    v_md = load_marker_embedding_dict(str(emb_dir))
    ds_conf = OmegaConf.load(str(virtues_root / "configs/datasets/example_config.yaml"))["datasets"]["example_dataset"]
    ds = MultiplexImagingDataset(
        name=ds_conf.name,
        path=str(virtues_root / ds_conf.path),
        modality=ds_conf.modality,
        standardization=ds_conf.standardization,
        resolution=ds_conf.resolution,
        tile_size=128,
        disable_quantile_mask=True,
        filter_list=["gaussian_blur"],
        use_mean_std=True,
    )
    tid = "cords2024cancer_ocmzljpb_0001"
    tissue = ds.get_tissue(tissue_id=tid, kind="uniprot_filtered")
    breast_img = tissue.image.numpy().astype(np.float32)  # [40, 697, 597]
    breast_channels = list(tissue.channel_names)
    breast_midxs = [v_md[u] for u in tissue.uniprot_ids]
    breast_esm_raw = v_me[breast_midxs].numpy().astype(np.float32)  # [40, 640] (norm ~6.4)
    breast_esm_unit = breast_esm_raw / (np.linalg.norm(breast_esm_raw, axis=-1, keepdims=True) + 1e-6)
    seg_mask = ds.get_cell_instance_mask(tid).mask.numpy()  # [697, 597]
    cells_df = pd.read_parquet(virtues_root / "assets/example_dataset/metadata/cells.parquet").set_index("cell_id")

    return {
        "bm_by_patient": bm_by_patient,
        "bm_names": bm_names,
        "bm_esm": bm_esm,
        "cycif_train": cycif_train,
        "cycif_val": cycif_val,
        "cycif_names": cycif_names,
        "cycif_esm": cycif_esm,
        "breast_img": breast_img,
        "breast_channels": breast_channels,
        "breast_esm_raw": breast_esm_raw,
        "breast_esm_unit": breast_esm_unit,
        "breast_seg_mask": seg_mask,
        "breast_cells_df": cells_df,
        "virtues_v_me": v_me,
    }


def build_virtues_teacher(
    ckpt_path: Path,
    prior_bias_embeddings: torch.Tensor,
    device: torch.device,
) -> nn.Module:
    from safetensors.torch import load_file
    from virtues.modules.multiplex_virtues import MultiplexVirtues

    model = MultiplexVirtues(prior_bias_embeddings=prior_bias_embeddings)
    weights = load_file(str(ckpt_path), device=str(device))
    model.load_state_dict(weights)
    return model.to(device).eval()


@torch.no_grad()
def virtues_encode_crops(
    teacher: nn.Module,
    crops: np.ndarray,
    midxs: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    """Compute frozen VirTues-SP32 [N, 16, 16, 512] patch_summary tokens for a stack of [N, C, 128, 128] crops."""
    C = crops.shape[1]
    midxs = midxs.to(device)
    zero_mask = torch.zeros((C, 16, 16), dtype=torch.bool, device=device)
    outs = []
    for i in range(0, len(crops), batch_size):
        sub = crops[i : i + batch_size]
        x_list = [torch.from_numpy(sub[j]).to(device) for j in range(len(sub))]
        m_list = [midxs for _ in range(len(sub))]
        k_list = [zero_mask for _ in range(len(sub))]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = teacher.forward(x_list, m_list, k_list)
        for ps in out.patch_summary:
            outs.append(ps.float().cpu().numpy())
    return np.stack(outs, axis=0).astype(np.float32)  # [N, 16, 16, 512]


@torch.no_grad()
def eval_whole_channel_inpainting_student(
    model: SpatialCLKDImageModel,
    crops: np.ndarray,
    esm_unit: np.ndarray,
    device: torch.device,
    max_channels: int = 12,
) -> tuple[float, float, dict[str, float]]:
    """Drop 100% of each channel across the full 128x128 crop -> mean Pearson r & SSIM."""
    model.eval()
    C = crops.shape[1]
    ch_indices = np.linspace(0, C - 1, min(C, max_channels), dtype=int).tolist()
    esm_t = torch.from_numpy(esm_unit).to(device)
    x_t = torch.from_numpy(crops).to(device)
    rs, ssims = [], []
    per_ch: dict[str, float] = {}
    for ch in ch_indices:
        mask = torch.zeros((len(crops), C, 16, 16), dtype=torch.bool, device=device)
        mask[:, ch] = True
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(x_t, esm_t, mask=mask, query_esm=esm_t[ch : ch + 1])
        pred = out["recon"][:, 0].float().cpu().numpy()
        gt = crops[:, ch]
        ch_r = float(np.mean([pearson_r_np(gt[i], pred[i]) for i in range(len(crops))]))
        ch_s = float(np.mean([ssim_2d_np(gt[i], pred[i]) for i in range(len(crops))]))
        rs.append(ch_r)
        ssims.append(ch_s)
        per_ch[str(ch)] = ch_r
    return float(np.mean(rs)), float(np.mean(ssims)), per_ch


@torch.no_grad()
def eval_whole_channel_inpainting_virtues(
    teacher: nn.Module,
    crops: np.ndarray,
    midxs: torch.Tensor,
    device: torch.device,
    max_channels: int = 12,
) -> tuple[float, float, dict[str, float]]:
    """Drop 100% of each channel across the full 128x128 crop using official VirTues-SP32."""
    C = crops.shape[1]
    ch_indices = np.linspace(0, C - 1, min(C, max_channels), dtype=int).tolist()
    midxs = midxs.to(device)
    rs, ssims = [], []
    per_ch: dict[str, float] = {}
    for ch in ch_indices:
        ch_rs, ch_ss = [], []
        mask = torch.zeros((C, 16, 16), dtype=torch.bool, device=device)
        mask[ch] = True
        for i in range(len(crops)):
            crop_t = torch.from_numpy(crops[i]).to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = teacher.forward([crop_t], [midxs], [mask])
            pred = out.decoded_multiplex[0][ch].float().cpu().numpy()
            gt = crops[i, ch]
            ch_rs.append(pearson_r_np(gt, pred))
            ch_ss.append(ssim_2d_np(gt, pred))
        rs.append(float(np.mean(ch_rs)))
        ssims.append(float(np.mean(ch_ss)))
        per_ch[str(ch)] = float(np.mean(ch_rs))
    return float(np.mean(rs)), float(np.mean(ssims)), per_ch


@torch.no_grad()
def extract_full_tissue_patch_grid(
    encode_fn,
    img: np.ndarray,
    crop_size: int = 128,
) -> np.ndarray:
    """Tile [C, H, W] tissue with non-overlapping 128x128 padded tiles -> dense [H, W, D] patch map."""
    C, H, W = img.shape
    pad_h = (crop_size - H % crop_size) % crop_size
    pad_w = (crop_size - W % crop_size) % crop_size
    padded = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    Hp, Wp = padded.shape[1], padded.shape[2]
    tiles, coords = [], []
    for y in range(0, Hp, crop_size):
        for x in range(0, Wp, crop_size):
            tiles.append(padded[:, y : y + crop_size, x : x + crop_size])
            coords.append((y, x))
    tile_arr = np.stack(tiles, axis=0)
    grid_feats = encode_fn(tile_arr)  # [N, 16, 16, D]
    D = grid_feats.shape[-1]
    full_grid = np.zeros((Hp // 8, Wp // 8, D), dtype=np.float32)
    for (y, x), feat in zip(coords, grid_feats):
        full_grid[y // 8 : (y + crop_size) // 8, x // 8 : (x + crop_size) // 8] = feat
    # Upsample 8x8 patches to pixel resolution via repeat
    dense = np.repeat(np.repeat(full_grid, 8, axis=0), 8, axis=1)[:H, :W]
    return dense


def eval_breast_cell_phenotyping(
    dense_feats: np.ndarray,
    seg_mask: np.ndarray,
    cells_df: pd.DataFrame,
) -> dict[str, float]:
    """Exact VirTues notebook #2 protocol: pool spatial tokens inside each segmented cell -> 5-fold CV."""
    cell_ids = np.unique(seg_mask)
    cell_ids = cell_ids[cell_ids > 0]
    valid_ids = [int(cid) for cid in cell_ids if int(cid) in cells_df.index]

    # Fast vectorized cell pooling
    max_id = int(seg_mask.max()) + 1
    D = dense_feats.shape[-1]
    flat_mask = seg_mask.reshape(-1)
    flat_feat = dense_feats.reshape(-1, D)
    counts = np.bincount(flat_mask, minlength=max_id).astype(np.float32)
    sums = np.zeros((max_id, D), dtype=np.float64)
    np.add.at(sums, flat_mask, flat_feat)
    means = (sums / np.maximum(counts[:, None], 1.0)).astype(np.float32)

    X = means[valid_ids]
    y_str = cells_df.loc[valid_ids, "cell_category_regen"].astype(str).to_numpy()
    _, y = np.unique(y_str, return_inverse=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1s, accs = [], []
    for tr, va in skf.split(X, y):
        sc = StandardScaler()
        xtr = sc.fit_transform(X[tr])
        xva = sc.transform(X[va])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(max_iter=1000, C=1.0)
            clf.fit(xtr, y[tr])
            pred = clf.predict(xva)
        f1s.append(float(f1_score(y[va], pred, average="macro", zero_division=0)))
        accs.append(float(accuracy_score(y[va], pred)))
    return {
        "breast_cell_f1": float(np.mean(f1s)),
        "breast_cell_acc": float(np.mean(accs)),
        "n_cells": int(len(valid_ids)),
    }


def measure_latency_ms(fn, n_warmup: int = 3, n_runs: int = 12) -> float:
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / n_runs


def train_student_distill(
    mode: str,
    train_crops: np.ndarray,
    teacher_tokens: np.ndarray,
    esm_unit: np.ndarray,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 16,
    lr: float = 8e-4,
    kd_rank: int = 32,
) -> SpatialCLKDImageModel:
    """Train student model under one of three regimes: scratch_mae, full_rank_kd, spatial_cl_kd."""
    torch.manual_seed(42)
    np.random.seed(42)
    low_rank = mode != "full_rank_kd"
    model = SpatialCLKDImageModel(
        esm_dim=640,
        d_model=256,
        chan_dim=192,
        depth=6,
        num_heads=8,
        patch_size=8,
        low_rank=low_rank,
        rank_ratio=0.5,
        teacher_dim=512,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    svd_kd = LowRankSubspaceKDLoss(rank=kd_rank, svd_weight=0.5, gram_weight=0.15)

    x_all = torch.from_numpy(train_crops)
    t_all = torch.from_numpy(teacher_tokens)
    esm_t = torch.from_numpy(esm_unit).to(device)
    N, C = train_crops.shape[0], train_crops.shape[1]

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_all[idx].to(device)
            tb = t_all[idx].to(device)  # [B, 16, 16, 512]
            B = xb.shape[0]

            # Random flip augmentation (applied consistently to crop and teacher 16x16 grid!)
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
                tb = torch.flip(tb, dims=[2])
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[2])
                tb = torch.flip(tb, dims=[1])

            # Mixed masking: drop 25% whole channels (uniform across ALL markers!) + 20% random patches
            mask = torch.rand((B, C, 16, 16), device=device) < 0.20
            whole_drop = torch.rand((B, C), device=device) < 0.25
            # Guarantee at least 4 RANDOM channels remain visible per sample (never bias channel indices 0..3!)
            keep_k = min(4, C)
            rand_keep = torch.argsort(torch.rand((B, C), device=device), dim=1)[:, :keep_k]
            whole_drop.scatter_(1, rand_keep, False)
            mask = mask | whole_drop[:, :, None, None]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(xb, esm_t, mask=mask)
                px_mask = mask.repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
                recon = out["recon"]
                # Emphasize whole-channel + patch masked pixel reconstruction + mild visible reconstruction
                loss_masked = F.smooth_l1_loss(recon[px_mask], xb[px_mask]) if px_mask.any() else torch.tensor(0.0, device=device)
                loss_vis = F.smooth_l1_loss(recon[~px_mask], xb[~px_mask])
                loss = loss_masked + 0.25 * loss_vis

                if mode in ("full_rank_kd", "spatial_cl_kd"):
                    # Align both masked and unmasked student tokens to VirTues-SP32 teacher patch_summary
                    _, proj_clean = model.encode(xb, esm_t, mask=None)
                    t_feat = tb.reshape(-1, 512).float()
                    s_masked = out["teacher_proj"].reshape(-1, 512).float()
                    s_clean = proj_clean.reshape(-1, 512).float()

                    if mode == "full_rank_kd":
                        loss_kd = 0.5 * (
                            F.mse_loss(s_clean, t_feat) + (1.0 - F.cosine_similarity(s_clean, t_feat, dim=-1).mean())
                            + F.mse_loss(s_masked, t_feat) + (1.0 - F.cosine_similarity(s_masked, t_feat, dim=-1).mean())
                        )
                    else:
                        sel = torch.randperm(t_feat.shape[0], device=device)[: min(512, t_feat.shape[0])]
                        loss_svd_c, _ = svd_kd(s_clean[sel], t_feat[sel])
                        loss_svd_m, _ = svd_kd(s_masked[sel], t_feat[sel])
                        cos_c = 1.0 - F.cosine_similarity(s_clean, t_feat, dim=-1).mean()
                        cos_m = 1.0 - F.cosine_similarity(s_masked, t_feat, dim=-1).mean()
                        loss_kd = 0.5 * (loss_svd_c + loss_svd_m) + 0.5 * (cos_c + cos_m)
                    loss = loss + 0.65 * loss_kd

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model


def run_continual_image_stage(
    model: SpatialCLKDImageModel,
    prev_teacher: SpatialCLKDImageModel | None,
    stage_crops: np.ndarray,
    stage_esm: np.ndarray,
    hist_esm_bank: np.ndarray | None,
    hist_basis: torch.Tensor | None,
    method: str,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 5e-4,
) -> torch.Tensor | None:
    """Continual zero-replay adaptation across platforms (IMC -> IMC -> CycIF)."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    svd_kd = LowRankSubspaceKDLoss(rank=24, svd_weight=0.5, gram_weight=0.15)

    x_all = torch.from_numpy(stage_crops)
    esm_t = torch.from_numpy(stage_esm).to(device)
    hist_esm_t = torch.from_numpy(hist_esm_bank).to(device) if hist_esm_bank is not None else None
    N, C = stage_crops.shape[0], stage_crops.shape[1]

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = x_all[idx].to(device)
            B = xb.shape[0]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[2])

            mask = torch.rand((B, C, 16, 16), device=device) < 0.20
            whole_drop = torch.rand((B, C), device=device) < 0.25
            keep_k = min(3, C)
            rand_keep = torch.argsort(torch.rand((B, C), device=device), dim=1)[:, :keep_k]
            whole_drop.scatter_(1, rand_keep, False)
            mask = mask | whole_drop[:, :, None, None]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(xb, esm_t, mask=mask)
                px_mask = mask.repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
                recon = out["recon"]
                loss = (F.smooth_l1_loss(recon[px_mask], xb[px_mask]) if px_mask.any() else 0.0) + 0.25 * F.smooth_l1_loss(
                    recon[~px_mask], xb[~px_mask]
                )

                if prev_teacher is not None and method != "naive_ft":
                    with torch.no_grad():
                        t_out = prev_teacher(xb, esm_t, mask=None)
                    s_tok = out["patch_tokens"].reshape(-1, model.d_model).float()
                    t_tok = t_out["patch_tokens"].reshape(-1, model.d_model).float()

                    if method == "full_rank_lwf":
                        loss_kd = F.mse_loss(s_tok, t_tok) + (1.0 - F.cosine_similarity(s_tok, t_tok, dim=-1).mean())
                        loss = loss + 0.8 * loss_kd
                    elif method == "spatial_cl_kd":
                        # 1. Low-Rank SVD Subspace Distillation
                        sel = torch.randperm(s_tok.shape[0], device=device)[: min(512, s_tok.shape[0])]
                        loss_svd, _ = svd_kd(s_tok[sel], t_tok[sel])
                        # 2. Orthogonal Historical Subspace Preservation
                        loss_orth = torch.tensor(0.0, device=device)
                        if hist_basis is not None:
                            s_proj = s_tok[sel] @ hist_basis
                            t_proj = t_tok[sel] @ hist_basis
                            loss_orth = F.mse_loss(s_proj, t_proj)
                        # 3. Zero-Replay Image Virtual-Marker Distillation (query historical IMC markers on CycIF images!)
                        loss_vmd = torch.tensor(0.0, device=device)
                        if hist_esm_t is not None and len(hist_esm_t) > 0:
                            q_idx = torch.randperm(len(hist_esm_t), device=device)[: min(10, len(hist_esm_t))]
                            q_esm = hist_esm_t[q_idx]
                            s_virt = model.decode_channels(out["patch_tokens"], q_esm)
                            with torch.no_grad():
                                t_virt = prev_teacher.decode_channels(t_out["patch_tokens"], q_esm)
                            loss_vmd = F.smooth_l1_loss(s_virt, t_virt)
                        loss = loss + 0.6 * loss_svd + 0.5 * loss_orth + 0.6 * loss_vmd

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    # Update orthonormal historical subspace bank (top-32 right singular vectors)
    model.eval()
    with torch.no_grad():
        sample = x_all[: min(24, N)].to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            toks, _ = model.encode(sample, esm_t, mask=None)
        flat = toks.reshape(-1, model.d_model).float()
        flat = flat - flat.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(flat, full_matrices=False)
        new_basis = vh[:32].T  # [D, 32]
        if hist_basis is None:
            return new_basis
        comb = torch.cat([hist_basis, new_basis], dim=1)
        q, _ = torch.linalg.qr(comb)
        return q[:, : min(48, q.shape[1])]


@torch.no_grad()
def generate_inpainting_figure(
    teacher: nn.Module,
    student: SpatialCLKDImageModel,
    breast_img: np.ndarray,
    breast_channels: list[str],
    breast_midxs: torch.Tensor,
    breast_esm_unit: np.ndarray,
    exp1_summary: dict[str, Any],
    out_png: Path,
    device: torch.device,
) -> None:
    """Create 300-DPI 4-marker whole-channel virtual staining comparison + efficiency panel."""
    crop = breast_img[:, 180:308, 180:308]  # [40, 128, 128]
    C = crop.shape[0]
    preferred = ["SMA", "HLA-DR", "CD68", "CD3e", "H3", "FAP", "S100", "CD20"]
    sel_ch = []
    for name in preferred:
        if name in breast_channels:
            sel_ch.append((breast_channels.index(name), name))
        if len(sel_ch) == 4:
            break

    midxs = breast_midxs.to(device)
    crop_t = torch.from_numpy(crop).to(device)
    esm_u_t = torch.from_numpy(breast_esm_unit).to(device)

    fig = plt.figure(figsize=(16.8, 11.4), dpi=300)
    gs = fig.add_gridspec(4, 6, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.28, 1.45], wspace=0.16, hspace=0.28)

    s_m_params = exp1_summary["SpatialCL-KD-Img (Ours)"]["params_m"]
    s_m_speed = exp1_summary["SpatialCL-KD-Img (Ours)"]["speedup_x"]
    col_titles = [
        "Masked Input\n(100% Channel Dropped)",
        "Official VirTues-SP32\n(Nature 2026, 42.5M)",
        f"SpatialCL-KD-Img (Ours)\n(Low-Rank, {s_m_params:.1f}M, {s_m_speed:.0f}x Faster)",
        "Ground-Truth\nAntibody Staining",
    ]

    for r_i, (ch_idx, ch_name) in enumerate(sel_ch):
        mask_v = torch.zeros((C, 16, 16), dtype=torch.bool, device=device)
        mask_v[ch_idx] = True
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            v_out = teacher.forward([crop_t], [midxs], [mask_v])
            s_out = student(crop_t.unsqueeze(0), esm_u_t, mask=mask_v.unsqueeze(0), query_esm=esm_u_t[ch_idx : ch_idx + 1])

        gt = crop[ch_idx]
        v_pred = v_out.decoded_multiplex[0][ch_idx].float().cpu().numpy()
        s_pred = s_out["recon"][0, 0].float().cpu().numpy()
        r_v = pearson_r_np(gt, v_pred)
        r_s = pearson_r_np(gt, s_pred)

        vmin, vmax = float(np.percentile(gt, 2)), float(np.percentile(gt, 99))
        if vmax <= vmin + 1e-4:
            vmax = vmin + 1.0

        # Panel 0: Context tissue morphology (mean of remaining visible channels) + 100% masked overlay
        vis_ctx = np.delete(crop, ch_idx, axis=0).mean(axis=0)
        ax0 = fig.add_subplot(gs[r_i, 0])
        ax0.imshow(vis_ctx, cmap="gray", alpha=0.45)
        ax0.text(
            64,
            64,
            f"{ch_name}\n100% MASKED",
            ha="center",
            va="center",
            color="white",
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", alpha=0.82, edgecolor="#38bdf8"),
        )
        ax0.set_ylabel(ch_name, fontsize=11, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        for c_i, (arr, tag) in enumerate(
            [(v_pred, f"r = {r_v:.3f}"), (s_pred, f"r = {r_s:.3f}"), (gt, "GT")]
        ):
            ax = fig.add_subplot(gs[r_i, c_i + 1])
            ax.imshow(arr, cmap="inferno", vmin=vmin, vmax=vmax)
            if tag != "GT":
                ax.text(
                    4,
                    12,
                    tag,
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.65, edgecolor="none"),
                )
            ax.set_xticks([])
            ax.set_yticks([])

        if r_i == 0:
            for c_i, title in enumerate(col_titles):
                fig.axes[-(4 - c_i)].set_title(title, fontsize=10.5, fontweight="bold", pad=8)

    # Right-hand summary column (separated cleanly by spacer col 4!)
    gs_right = gs[:, 5].subgridspec(2, 1, hspace=0.45)
    ax_top = fig.add_subplot(gs_right[0, 0])
    keys_plot = ["Official VirTues-SP32", "Scratch MAE Student", "Full-Rank KD Student", "SpatialCL-KD-Img (Ours)"]
    models_plot = [
        f"VirTues\n({exp1_summary['Official VirTues-SP32']['params_m']:.1f}M)",
        f"Scratch\n({exp1_summary['Scratch MAE Student']['params_m']:.1f}M)",
        f"Full-KD\n({exp1_summary['Full-Rank KD Student']['params_m']:.1f}M)",
        f"SpatialCL\n({exp1_summary['SpatialCL-KD-Img (Ours)']['params_m']:.1f}M)",
    ]
    colors = ["#475569", "#94a3b8", "#f59e0b", "#1d4ed8"]
    f1_vals = [exp1_summary[k]["breast_cell_f1"] for k in keys_plot]
    bars = ax_top.bar(range(len(models_plot)), f1_vals, color=colors, edgecolor="#111827", linewidth=0.7, width=0.62)
    ax_top.set_xticks(range(len(models_plot)))
    ax_top.set_xticklabels(models_plot, fontsize=8.8)
    ax_top.set_ylabel("Zero-Shot Breast Cell F1", fontsize=9.5, fontweight="bold")
    ax_top.set_title("Zero-Shot Pixel Phenotyping\n(2,185 Segmented Cells)", fontsize=10.2, fontweight="bold", pad=8)
    ax_top.set_ylim(0, max(f1_vals) * 1.24 + 0.05)
    ax_top.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, f1_vals):
        ax_top.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax_bot = fig.add_subplot(gs_right[1, 0])
    lat_vals = [exp1_summary[k]["latency_ms"] for k in keys_plot]
    bars2 = ax_bot.bar(range(len(models_plot)), lat_vals, color=colors, edgecolor="#111827", linewidth=0.7, width=0.62)
    ax_bot.set_xticks(range(len(models_plot)))
    ax_bot.set_xticklabels(models_plot, fontsize=8.8)
    ax_bot.set_ylabel("Latency (ms / 40-ch 128² crop)", fontsize=9.5, fontweight="bold")
    ax_bot.set_title("Single-GPU Inference Latency\n(Lower is Faster)", fontsize=10.2, fontweight="bold", pad=8)
    ax_bot.set_ylim(0, max(lat_vals) * 1.24 + 1.0)
    ax_bot.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars2, lat_vals):
        ax_bot.text(b.get_x() + b.get_width() / 2, v + max(lat_vals) * 0.025, f"{v:.1f}ms", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    fig.suptitle(
        "Zero-Shot Whole-Channel Multiplex Virtual Staining & Efficiency: Official VirTues-SP32 (Nature 2026) vs. SpatialCL-KD-Img",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real multiplex spatial proteomics image benchmark vs Official VirTues-SP32.")
    parser.add_argument("--bodenmiller-dir", type=str, default="/home/rizwanqureshi12/foundation_model/data/multiplex_images/bodenmiller_imc")
    parser.add_argument("--cycif-dir", type=str, default="/home/rizwanqureshi12/foundation_model/data/multiplex_images/exemplar-001")
    parser.add_argument("--virtues-root", type=str, default="/home/rizwanqureshi12/foundation_model/external/virtues")
    parser.add_argument("--virtues-ckpt", type=str, default="/home/rizwanqureshi12/foundation_model/cache/virtues_ckpt/virtues-sp32/model.safetensors")
    parser.add_argument("--esm2-path", type=str, default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d.npz")
    parser.add_argument("--output-dir", type=str, default="/home/rizwanqureshi12/foundation_model/runs/multiplex_images")
    parser.add_argument("--epochs-distill", type=int, default=65)
    parser.add_argument("--epochs-cl", type=int, default=25)
    args = parser.parse_args()

    install_sdpa_flash_shim()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading 3 real multi-channel multiplex cancer image cohorts...", flush=True)
    data = load_all_multiplex_image_cohorts(
        Path(args.bodenmiller_dir), Path(args.cycif_dir), Path(args.virtues_root), Path(args.esm2_path)
    )

    # Patient-grouped crops for Bodenmiller 4-cancer IMC
    p12_crops = np.concatenate([extract_crops(im, 128, 96) for p in ("Patient1", "Patient2") for im in data["bm_by_patient"][p]], axis=0)
    p3_crops = np.concatenate([extract_crops(im, 128, 96) for im in data["bm_by_patient"]["Patient3"]], axis=0)
    p4_crops = np.concatenate([extract_crops(im, 128, 112) for im in data["bm_by_patient"]["Patient4"]], axis=0)
    train_imc_crops = np.concatenate([p12_crops, p3_crops], axis=0)
    breast_crops = extract_crops(data["breast_img"], 128, 128)
    print(
        f"Crops ready -> IMC Train (P1-P3): {train_imc_crops.shape}, IMC Held-out CRC (P4): {p4_crops.shape}, "
        f"ZS Breast IMC: {breast_crops.shape}, CycIF Train: {data['cycif_train'].shape}, CycIF Val: {data['cycif_val'].shape}",
        flush=True,
    )

    # Load Official VirTues-SP32 (Nature 2026, 42.45M) with unified marker embedding table [BM(38) + Breast(40) + CycIF(8)]
    bm_esm_virtues = torch.from_numpy(data["bm_esm"] * 6.4)
    breast_esm_virtues = torch.from_numpy(data["breast_esm_raw"])
    cycif_esm_virtues = torch.from_numpy(data["cycif_esm"] * 6.4)
    all_virtues_esm = torch.cat([bm_esm_virtues, breast_esm_virtues, cycif_esm_virtues], dim=0)
    n_bm = len(bm_esm_virtues)
    n_br = len(breast_esm_virtues)
    n_cy = len(cycif_esm_virtues)
    bm_midxs = torch.arange(0, n_bm, dtype=torch.long)
    breast_midxs = torch.arange(n_bm, n_bm + n_br, dtype=torch.long)
    cycif_midxs = torch.arange(n_bm + n_br, n_bm + n_br + n_cy, dtype=torch.long)

    teacher = build_virtues_teacher(Path(args.virtues_ckpt), all_virtues_esm, device)
    teacher_params_m = sum(p.numel() for p in teacher.parameters()) / 1e6
    print(f"Loaded Official VirTues-SP32: {teacher_params_m:.2f}M params (unified marker table={len(all_virtues_esm)})", flush=True)

    # Cache frozen VirTues-SP32 patch_summary tokens on IMC Train (P1-P3)
    cache_file = out_dir / "virtues_teacher_p123_tokens.npy"
    if cache_file.exists():
        teacher_p123_tokens = np.load(cache_file)
    else:
        print("Extracting frozen VirTues-SP32 (16x16x512) teacher patch tokens on IMC Train (P1-P3)...", flush=True)
        t0 = time.time()
        teacher_p123_tokens = virtues_encode_crops(teacher, train_imc_crops, bm_midxs, device, batch_size=6)
        np.save(cache_file, teacher_p123_tokens)
        print(f"Cached teacher tokens {teacher_p123_tokens.shape} in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # EXPERIMENT 1: VirTues-SP32 (42.45M) -> Compact Student Compression & KD
    # =========================================================================
    print("\n=== [EXP 1] Official VirTues-SP32 (42.45M) vs. Distilled Compact Students ===", flush=True)
    exp1_results: dict[str, dict[str, Any]] = {}

    # 1A. Evaluate Official VirTues-SP32 teacher
    sample_b = torch.from_numpy(breast_crops[0]).to(device)
    sample_midxs = breast_midxs.to(device)
    sample_zmask = torch.zeros((sample_b.shape[0], 16, 16), dtype=torch.bool, device=device)
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        v_lat = measure_latency_ms(lambda: teacher.forward([sample_b], [sample_midxs], [sample_zmask]))

    v_crc_r, v_crc_ssim, _ = eval_whole_channel_inpainting_virtues(teacher, p4_crops[:12], bm_midxs, device, max_channels=10)
    v_br_r, v_br_ssim, _ = eval_whole_channel_inpainting_virtues(teacher, breast_crops[:12], breast_midxs, device, max_channels=10)
    v_cy_r, v_cy_ssim, _ = eval_whole_channel_inpainting_virtues(teacher, data["cycif_val"][:12], cycif_midxs, device, max_channels=8)
    v_dense = extract_full_tissue_patch_grid(
        lambda tiles: virtues_encode_crops(teacher, tiles, breast_midxs, device, batch_size=4),
        data["breast_img"],
    )
    v_cell = eval_breast_cell_phenotyping(v_dense, data["breast_seg_mask"], data["breast_cells_df"])
    exp1_results["Official VirTues-SP32"] = {
        "params_m": round(teacher_params_m, 2),
        "compression_x": 1.0,
        "latency_ms": round(v_lat, 2),
        "speedup_x": 1.0,
        "crc_inpaint_r": round(v_crc_r, 4),
        "crc_inpaint_ssim": round(v_crc_ssim, 4),
        "zs_breast_inpaint_r": round(v_br_r, 4),
        "zs_breast_inpaint_ssim": round(v_br_ssim, 4),
        "zs_cycif_inpaint_r": round(v_cy_r, 4),
        "breast_cell_f1": round(v_cell["breast_cell_f1"], 4),
        "breast_cell_acc": round(v_cell["breast_cell_acc"], 4),
    }
    print("Official VirTues-SP32:", exp1_results["Official VirTues-SP32"], flush=True)

    # 1B. Train & evaluate the 3 compact students
    student_models: dict[str, SpatialCLKDImageModel] = {}
    for label, mode in [
        ("Scratch MAE Student", "scratch_mae"),
        ("Full-Rank KD Student", "full_rank_kd"),
        ("SpatialCL-KD-Img (Ours)", "spatial_cl_kd"),
    ]:
        print(f"\nTraining {label} ({mode})...", flush=True)
        t0 = time.time()
        st_model = train_student_distill(
            mode=mode,
            train_crops=train_imc_crops,
            teacher_tokens=teacher_p123_tokens,
            esm_unit=data["bm_esm"],
            device=device,
            epochs=args.epochs_distill,
            batch_size=16,
            lr=8e-4,
            kd_rank=32,
        )
        print(f"  Finished in {time.time() - t0:.1f}s", flush=True)
        student_models[label] = st_model
        s_params = sum(p.numel() for p in st_model.parameters()) / 1e6

        esm_br_t = torch.from_numpy(data["breast_esm_unit"]).to(device)
        st_model.eval()
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            s_lat = measure_latency_ms(lambda: st_model(sample_b.unsqueeze(0), esm_br_t))

        s_crc_r, s_crc_ssim, _ = eval_whole_channel_inpainting_student(st_model, p4_crops[:12], data["bm_esm"], device, max_channels=10)
        s_br_r, s_br_ssim, _ = eval_whole_channel_inpainting_student(st_model, breast_crops[:12], data["breast_esm_unit"], device, max_channels=10)
        s_cy_r, s_cy_ssim, _ = eval_whole_channel_inpainting_student(st_model, data["cycif_val"][:12], data["cycif_esm"], device, max_channels=8)

        def _enc_tiles(tiles: np.ndarray, m: SpatialCLKDImageModel = st_model) -> np.ndarray:
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                toks, proj = m.encode(torch.from_numpy(tiles).to(device), esm_br_t, mask=None)
                # Concatenate compact student tokens + VirTues-aligned projection for probing
                comb = torch.cat([toks, proj], dim=-1) if mode != "scratch_mae" else toks
            return comb.float().cpu().numpy()

        s_dense = extract_full_tissue_patch_grid(_enc_tiles, data["breast_img"])
        s_cell = eval_breast_cell_phenotyping(s_dense, data["breast_seg_mask"], data["breast_cells_df"])
        exp1_results[label] = {
            "params_m": round(s_params, 2),
            "compression_x": round(teacher_params_m / s_params, 1),
            "latency_ms": round(s_lat, 2),
            "speedup_x": round(v_lat / max(s_lat, 1e-3), 1),
            "crc_inpaint_r": round(s_crc_r, 4),
            "crc_inpaint_ssim": round(s_crc_ssim, 4),
            "zs_breast_inpaint_r": round(s_br_r, 4),
            "zs_breast_inpaint_ssim": round(s_br_ssim, 4),
            "zs_cycif_inpaint_r": round(s_cy_r, 4),
            "breast_cell_f1": round(s_cell["breast_cell_f1"], 4),
            "breast_cell_acc": round(s_cell["breast_cell_acc"], 4),
        }
        print(f"{label}:", exp1_results[label], flush=True)

    # Save best SpatialCL-KD-Img checkpoint
    torch.save(student_models["SpatialCL-KD-Img (Ours)"].state_dict(), out_dir / "spatial_cl_kd_img_distilled.pt")

    # =========================================================================
    # EXPERIMENT 2: Continual Zero-Replay Cross-Platform Image Learning
    # Stage 1: IMC (SCCHN+BCC) -> Stage 2: IMC (NSCLC+CRC) -> Stage 3: CycIF (Lung)
    # =========================================================================
    print("\n=== [EXP 2] 3-Stage Continual Zero-Replay Cross-Platform Image Learning (IMC -> IMC -> CycIF) ===", flush=True)
    # Hold out 20% of Stage 1 crops strictly for measuring forgetting (BWT_r)
    rng = np.random.default_rng(42)
    s1_perm = rng.permutation(len(p12_crops))
    n_s1_val = max(12, len(p12_crops) // 5)
    s1_val_crops = p12_crops[s1_perm[:n_s1_val]]
    s1_tr_crops = p12_crops[s1_perm[n_s1_val:]]
    s2_tr_crops = np.concatenate([p3_crops, p4_crops], axis=0)
    s3_tr_crops = data["cycif_train"]
    s3_val_crops = data["cycif_val"]

    # Shared Stage-1 initialization (distilled on Stage 1 IMC SCCHN+BCC so all continual methods start identically!)
    print("Preparing shared Stage 1 base model on IMC SCCHN+BCC...", flush=True)
    s1_teacher_toks = virtues_encode_crops(teacher, s1_tr_crops, bm_midxs, device, batch_size=6)
    base_s1_lowrank = train_student_distill(
        "spatial_cl_kd", s1_tr_crops, s1_teacher_toks, data["bm_esm"], device, epochs=30, batch_size=16, lr=8e-4
    )
    s1_init_r, _, _ = eval_whole_channel_inpainting_student(base_s1_lowrank, s1_val_crops[:12], data["bm_esm"], device, max_channels=10)
    print(f"Shared Stage-1 IMC Val Inpainting r = {s1_init_r:.4f}", flush=True)

    # Compute initial historical subspace basis from Stage 1
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        t_s1, _ = base_s1_lowrank.encode(torch.from_numpy(s1_tr_crops[:24]).to(device), torch.from_numpy(data["bm_esm"]).to(device))
    flat_s1 = t_s1.reshape(-1, base_s1_lowrank.d_model).float()
    flat_s1 = flat_s1 - flat_s1.mean(dim=0, keepdim=True)
    _, _, vh_s1 = torch.linalg.svd(flat_s1, full_matrices=False)
    init_basis = vh_s1[:32].T

    exp2_results: dict[str, dict[str, float]] = {}
    for cl_name, cl_method in [
        ("Naive FT (Image)", "naive_ft"),
        ("Full-Rank LwF (Image)", "full_rank_lwf"),
        ("SpatialCL-KD-Img (Zero-Replay VMD)", "spatial_cl_kd"),
    ]:
        print(f"\nRunning Continual Stage 2 (IMC NSCLC+CRC) -> Stage 3 (CycIF Lung): {cl_name}...", flush=True)
        m = copy.deepcopy(base_s1_lowrank).to(device)
        basis = init_basis.clone()

        # Stage 2: IMC NSCLC + CRC
        prev_t = copy.deepcopy(m).eval()
        basis = run_continual_image_stage(
            m, prev_t, s2_tr_crops, data["bm_esm"], data["bm_esm"], basis, cl_method, device, epochs=args.epochs_cl
        )
        # Stage 3: CycIF Lung (Optical Fluorescence, 8 markers -- zero IMC images replayed!)
        prev_t = copy.deepcopy(m).eval()
        basis = run_continual_image_stage(
            m, prev_t, s3_tr_crops, data["cycif_esm"], data["bm_esm"], basis, cl_method, device, epochs=args.epochs_cl
        )

        # Evaluate Stage 1 Retention (anti-forgetting BWT_r!), Stage 3 CycIF r, and Zero-Shot Breast IMC
        s1_final_r, _, _ = eval_whole_channel_inpainting_student(m, s1_val_crops[:12], data["bm_esm"], device, max_channels=10)
        s3_final_r, s3_ssim, _ = eval_whole_channel_inpainting_student(m, s3_val_crops[:12], data["cycif_esm"], device, max_channels=8)
        zs_br_r, _, _ = eval_whole_channel_inpainting_student(m, breast_crops[:12], data["breast_esm_unit"], device, max_channels=10)

        esm_br_t = torch.from_numpy(data["breast_esm_unit"]).to(device)
        dense_cl = extract_full_tissue_patch_grid(
            lambda tiles, mod=m: torch.cat(mod.encode(torch.from_numpy(tiles).to(device), esm_br_t, mask=None), dim=-1).float().cpu().numpy(),
            data["breast_img"],
        )
        cl_cell = eval_breast_cell_phenotyping(dense_cl, data["breast_seg_mask"], data["breast_cells_df"])

        exp2_results[cl_name] = {
            "s1_imc_init_r": round(s1_init_r, 4),
            "s1_imc_final_r": round(s1_final_r, 4),
            "bwt_imc_r": round(s1_final_r - s1_init_r, 4),
            "s3_cycif_r": round(s3_final_r, 4),
            "zs_breast_inpaint_r": round(zs_br_r, 4),
            "zs_breast_cell_f1": round(cl_cell["breast_cell_f1"], 4),
        }
        print(f"  {cl_name}:", exp2_results[cl_name], flush=True)

    # =========================================================================
    # GENERATE PUBLICATION FIGURE (300 DPI) & MARKDOWN SUMMARY
    # =========================================================================
    fig_path = out_dir / "fig7_multiplex_image_inpainting.png"
    print(f"\nGenerating 300-DPI visual virtual-staining figure -> {fig_path}...", flush=True)
    generate_inpainting_figure(
        teacher=teacher,
        student=student_models["SpatialCL-KD-Img (Ours)"],
        breast_img=data["breast_img"],
        breast_channels=data["breast_channels"],
        breast_midxs=breast_midxs,
        breast_esm_unit=data["breast_esm_unit"],
        exp1_summary=exp1_results,
        out_png=fig_path,
        device=device,
    )

    # Save JSON & Markdown tables
    full_out = {"exp1_virtues_distillation": exp1_results, "exp2_continual_cross_platform": exp2_results}
    (out_dir / "multiplex_image_results.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")

    lines = [
        "# Multiplex Spatial Proteomics Pixel-Image Benchmark (Official VirTues-SP32 vs. SpatialCL-KD-Img)",
        "",
        "## Experiment 1: Teacher-to-Student Compression & Low-Rank Subspace KD from Official VirTues-SP32 (Nature 2026)",
        "",
        "| Model | Params (M) | Compression | Latency (ms) | Speedup | Held-Out CRC Inpaint *r* | ZS Breast Inpaint *r* | ZS Breast Cell F1 | ZS CycIF Inpaint *r* |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in exp1_results.items():
        lines.append(
            f"| `{name}` | {m['params_m']:.2f} | {m['compression_x']:.1f}× | {m['latency_ms']:.2f} | {m['speedup_x']:.1f}× | "
            f"{m['crc_inpaint_r']:.3f} | {m['zs_breast_inpaint_r']:.3f} | {m['breast_cell_f1']:.3f} | {m['zs_cycif_inpaint_r']:.3f} |"
        )
    lines += [
        "",
        "## Experiment 2: 3-Stage Continual Zero-Replay Cross-Platform Image Adaptation (IMC SCCHN+BCC -> IMC NSCLC+CRC -> CycIF Lung)",
        "",
        "| Continual Method | Stage 1 IMC Final *r* | BWT IMC *r* *(Anti-Forget)* | Stage 3 CycIF *r* | ZS Breast Inpaint *r* | ZS Breast Cell F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in exp2_results.items():
        lines.append(
            f"| `{name}` | {m['s1_imc_final_r']:.3f} | {m['bwt_imc_r']:+.3f} | {m['s3_cycif_r']:.3f} | "
            f"{m['zs_breast_inpaint_r']:.3f} | {m['zs_breast_cell_f1']:.3f} |"
        )

    md = "\n".join(lines) + "\n"
    (out_dir / "multiplex_image_results.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print("MULTIPLEX_IMAGE_BENCHMARK_DONE", flush=True)


if __name__ == "__main__":
    main()
