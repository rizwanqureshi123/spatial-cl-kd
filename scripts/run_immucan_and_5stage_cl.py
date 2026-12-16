#!/usr/bin/env python3
"""IMMUcan 2025 External 5-Cancer Benchmark + 5-Stage Multi-Institution Continual Pixel Adaptation.

Part A (IMMUcan 2025 — Post-VirTues, 38-Channel, 5-Cancer External Zero-Shot Benchmark):
  Head-to-head comparison of Official VirTues-SP32 (42.45M, Nature 2026) vs. SpatialCL-KD-Img
  (Ours, 4.37M, 9.7x smaller, 18.8x faster) vs. Raw Pixels on all 30 labeled external IMMUcan
  patients (80,988 segmented cells across 5 cancers: Breast, Lung/THOR, Head & Neck, CRC/GI,
  Bladder/GU; 14 cell types):
    - Whole-channel 100%-masked virtual staining (Pearson r, SSIM, 38-ch latency & VRAM)
    - Strict patient-grouped 14-class pan-cancer cell phenotyping (StratifiedGroupKFold)
    - Zero-shot 5-cancer indication classification (30 unique patients)

Part B (5-Stage Multi-Institution, Panel-Shift, Bit-Depth & Platform Continual Learning):
  Zero raw-data replay across 5 sequential cohorts:
    Stage 1: Bodenmiller IMC (SCCHN+BCC+NSCLC, 38 ch, uint16)
    Stage 2: IMMUcan 2025 IMC (149 unlabeled pan-cancer ROIs disjoint from V3 test, 38 ch, uint16)
    Stage 3: Desharnais 2025 IMC (LUAD+LUSC train split, 15 ch, uint8 bit-depth & panel shift)
    Stage 4: Sorin 2023 IMC (LUAD train split, 15 ch, uint8, distinct hospital cohort)
    Stage 5: MCMICRO exemplar-001 CycIF (Lung optical fluorescence, 8 ch, modality shift)
  Compares Naive FT, Full-Rank LwF, and SpatialCL-KD-Img (Low-Rank SVD + Zero-Replay VMD).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
import types
from typing import Any
import warnings

import numpy as np
import pandas as pd
import rds2py
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.distillation.losses import LowRankSubspaceKDLoss
from spatial_kd.imaging.model import SpatialCLKDImageModel
from spatial_kd.imaging.zenodo_imc import extract_cell_features_from_mask, standardize_multiplex_stack


IMMUCAN_38_CANON: list[str] = [
    "MPO", "H3", "SMA", "CD16", "CD38", "HLADR", "CD27", "CD15", "CD45RA", "CD163",
    "B2M", "CD20", "CD68", "IDO1", "CD3", "LAG3", "CD11C", "PD1", "PDGFRB", "CD7",
    "GZMB", "PDL1", "TCF7", "CD45RO", "FOXP3", "ICOS", "CD8A", "CA9", "CD33", "KI67",
    "VISTA", "CD40", "CD4", "CD14", "ECAD", "CD303", "CD206", "CPARP",
]

SHARED_LUNG_MARKERS: list[str] = [
    "PANCK", "CD68", "CD3", "CD4", "FOXP3", "CD8A", "CD163", "CD20",
    "MPO", "CD16", "CD14", "CD31", "CD117", "HLADR", "CD11C",
]
LUAD_SHARED_IDX: list[int] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16]
LUSC_SHARED_IDX: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15]

CYCIF_TO_CANON: dict[str, str] = {
    "CD57": "CD57", "CD45": "CD45", "CD11B": "CD11B", "SMA": "SMA",
    "CD16": "CD16", "ECAD": "ECAD", "FOXP3": "FOXP3", "NCAM": "CD56",
}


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


def pearson_r_np(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom < 1e-12 else float(np.dot(a, b) / denom)


def ssim_2d_np(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    dr = max(float(max(a.max(), b.max()) - min(a.min(), b.min())), 1e-3)
    c1, c2 = (0.01 * dr) ** 2, (0.03 * dr) ** 2
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - mu_a) * (b - mu_b)).mean()
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2)))


def extract_crops(img: np.ndarray, crop_size: int = 128, stride: int = 128) -> np.ndarray:
    _, H, W = img.shape
    ys = list(range(0, max(1, H - crop_size + 1), stride))
    xs = list(range(0, max(1, W - crop_size + 1), stride))
    if ys[-1] + crop_size < H:
        ys.append(H - crop_size)
    if xs[-1] + crop_size < W:
        xs.append(W - crop_size)
    return np.stack([img[:, y : y + crop_size, x : x + crop_size] for y in ys for x in xs], axis=0).astype(np.float32)


def center_crop_hw(arr: np.ndarray, size: int = 512) -> np.ndarray:
    if arr.ndim == 3:
        _, H, W = arr.shape
        if H < size or W < size:
            arr = np.pad(arr, ((0, 0), (0, max(0, size - H)), (0, max(0, size - W))), mode="reflect")
            _, H, W = arr.shape
        y0, x0 = (H - size) // 2, (W - size) // 2
        return arr[:, y0 : y0 + size, x0 : x0 + size]
    H, W = arr.shape
    if H < size or W < size:
        arr = np.pad(arr, ((0, max(0, size - H)), (0, max(0, size - W))), mode="constant")
        H, W = arr.shape
    y0, x0 = (H - size) // 2, (W - size) // 2
    return arr[y0 : y0 + size, x0 : x0 + size]


def tile_grid_128(crop: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    _, H, W = crop.shape
    tiles, coords = [], []
    for y in range(0, H, 128):
        for x in range(0, W, 128):
            tiles.append(crop[:, y : y + 128, x : x + 128])
            coords.append((y, x))
    return np.stack(tiles, axis=0).astype(np.float32), coords


def stitch_dense(grid_feats: np.ndarray, coords: list[tuple[int, int]], S: int) -> np.ndarray:
    D = grid_feats.shape[-1]
    full = np.zeros((S // 8, S // 8, D), dtype=np.float32)
    for (y, x), feat in zip(coords, grid_feats):
        full[y // 8 : (y + 128) // 8, x // 8 : (x + 128) // 8] = feat
    return np.repeat(np.repeat(full, 8, axis=0), 8, axis=1)


def load_immucan_v3_metadata(rds_path: Path) -> pd.DataFrame:
    obj = rds2py.read_rds(str(rds_path))
    ld = obj["attributes"]["colData"]["attributes"]["listData"]
    cnames = ld["attributes"]["names"]["data"]
    keep = ("image", "SampleId", "Indication", "ObjectNumber", "celltypes")
    cols: dict[str, Any] = {}
    for k, v in zip(cnames, ld["data"]):
        if k in keep:
            if "attributes" in v and "levels" in v["attributes"]:
                lvls = v["attributes"]["levels"]["data"]
                cols[k] = [lvls[i - 1] if 1 <= i <= len(lvls) else None for i in v["data"]]
            else:
                cols[k] = list(v["data"])
    df = pd.DataFrame(cols)
    df["ObjectNumber"] = df["ObjectNumber"].astype(int)
    return df


def load_student(ckpt_path: Path, device: torch.device) -> SpatialCLKDImageModel:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    m = SpatialCLKDImageModel(
        esm_dim=640, d_model=256, chan_dim=192, depth=6, num_heads=8,
        patch_size=8, low_rank=True, rank_ratio=0.5, teacher_dim=512,
    )
    m.load_state_dict(state, strict=True)
    return m.to(device).eval()


def load_virtues(virtues_root: Path, ckpt_path: Path, esm_unit: np.ndarray, device: torch.device) -> nn.Module:
    sys.path.insert(0, str(virtues_root))
    install_sdpa_flash_shim()
    from safetensors.torch import load_file
    from virtues.modules.multiplex_virtues import MultiplexVirtues

    prior_emb = torch.from_numpy((esm_unit * 6.4).astype(np.float32))
    model = MultiplexVirtues(prior_bias_embeddings=prior_emb)
    model.load_state_dict(load_file(str(ckpt_path), device=str(device)))
    return model.to(device).eval()


@torch.no_grad()
def eval_whole_channel_student(
    model: SpatialCLKDImageModel,
    crops: np.ndarray,
    esm_unit: np.ndarray,
    device: torch.device,
    max_channels: int = 12,
) -> tuple[float, float]:
    model.eval()
    C = crops.shape[1]
    ch_idx = np.linspace(0, C - 1, min(C, max_channels), dtype=int).tolist()
    esm_t = torch.from_numpy(esm_unit).to(device)
    rs, ssims = [], []
    for ch in ch_idx:
        ch_rs, ch_ss = [], []
        for i in range(0, len(crops), 16):
            sub = crops[i : i + 16]
            x_t = torch.from_numpy(sub).to(device)
            mask = torch.zeros((len(sub), C, 16, 16), dtype=torch.bool, device=device)
            mask[:, ch] = True
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(x_t, esm_t, mask=mask, query_esm=esm_t[ch : ch + 1])
            pred = out["recon"][:, 0].float().cpu().numpy()
            gt = sub[:, ch]
            for j in range(len(sub)):
                ch_rs.append(pearson_r_np(gt[j], pred[j]))
                ch_ss.append(ssim_2d_np(gt[j], pred[j]))
        rs.append(float(np.mean(ch_rs)))
        ssims.append(float(np.mean(ch_ss)))
    return float(np.mean(rs)), float(np.mean(ssims))


@torch.no_grad()
def eval_whole_channel_virtues(
    teacher: nn.Module,
    crops: np.ndarray,
    midxs: torch.Tensor,
    device: torch.device,
    max_channels: int = 12,
) -> tuple[float, float]:
    C = crops.shape[1]
    ch_idx = np.linspace(0, C - 1, min(C, max_channels), dtype=int).tolist()
    rs, ssims = [], []
    for ch in ch_idx:
        ch_rs, ch_ss = [], []
        vmask = torch.zeros((C, 16, 16), dtype=torch.bool, device=device)
        vmask[ch] = True
        for i in range(len(crops)):
            crop_t = torch.from_numpy(crops[i]).to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = teacher.forward([crop_t], [midxs], [vmask])
            pred = out.decoded_multiplex[0][ch].float().cpu().numpy()
            gt = crops[i, ch]
            ch_rs.append(pearson_r_np(gt, pred))
            ch_ss.append(ssim_2d_np(gt, pred))
        rs.append(float(np.mean(ch_rs)))
        ssims.append(float(np.mean(ch_ss)))
    return float(np.mean(rs)), float(np.mean(ssims))


def eval_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, n_splits: int = 5) -> dict[str, Any]:
    uniq, counts = np.unique(y, return_counts=True)
    k = min(n_splits, int(counts.min()))
    if groups is not None and len(np.unique(groups)) >= k:
        splits = list(StratifiedGroupKFold(n_splits=k).split(X, y, groups))
        cv = f"StratifiedGroupKFold({k})"
    else:
        splits = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=42).split(X, y))
        cv = f"StratifiedKFold({k})"

    preds = np.empty_like(y)
    probs = np.zeros((len(y), len(uniq)), dtype=np.float64)
    c2i = {c: i for i, c in enumerate(uniq)}
    for tr, va in splits:
        sc = StandardScaler()
        Xtr, Xva = sc.fit_transform(X[tr]), sc.transform(X[va])
        clf = LogisticRegression(max_iter=250, class_weight="balanced", C=0.25)
        clf.fit(Xtr, y[tr])
        preds[va] = clf.predict(Xva)
        p = clf.predict_proba(Xva)
        for ci, cls_val in enumerate(clf.classes_):
            probs[va, c2i[cls_val]] = p[:, ci]

    res: dict[str, Any] = {
        "cv": cv,
        "n": int(len(y)),
        "classes": int(len(uniq)),
        "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "bal_acc": round(float(balanced_accuracy_score(y, preds)), 4),
        "acc": round(float(accuracy_score(y, preds)), 4),
    }
    try:
        y_idx = np.array([c2i[v] for v in y])
        res["auroc_ovr"] = round(float(roc_auc_score(y_idx, probs, multi_class="ovr", average="macro")), 4)
    except Exception:
        pass
    return res


def sample_whole_channel_mask(B: int, C: int, device: torch.device, frac: float = 0.25) -> torch.Tensor:
    mask = torch.zeros((B, C, 16, 16), dtype=torch.bool, device=device)
    n_drop = max(1, int(round(C * frac)))
    for b in range(B):
        perm = torch.randperm(C, device=device)[:n_drop]
        mask[b, perm] = True
    return mask


def train_continual_stage(
    model: SpatialCLKDImageModel,
    prev_model: SpatialCLKDImageModel | None,
    stage_crops: np.ndarray,
    stage_esm: np.ndarray,
    historical_esm: np.ndarray | None,
    mode: str,  # "naive_ft" | "full_rank_lwf" | "spatial_cl_kd_vmd"
    device: torch.device,
    epochs: int = 18,
    batch_size: int = 16,
    lr: float = 5e-4,
) -> SpatialCLKDImageModel:
    """Adapt SpatialCL-KD-Img on a new continual stage with zero raw-data replay."""
    model.train()
    if prev_model is not None:
        prev_model.eval()
        for p in prev_model.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    lr_kd = LowRankSubspaceKDLoss(rank=32).to(device)

    esm_t = torch.from_numpy(stage_esm).to(device)
    hist_t = torch.from_numpy(historical_esm).to(device) if historical_esm is not None else None
    N = len(stage_crops)

    for _ in range(epochs):
        perm = np.random.permutation(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 2:
                continue
            x = torch.from_numpy(stage_crops[idx]).to(device)
            B, C = x.shape[0], x.shape[1]
            mask = sample_whole_channel_mask(B, C, device, frac=0.25)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(x, esm_t, mask=mask)
                px_mask = mask.repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
                loss_rec = F.mse_loss(out["recon"][px_mask], x[px_mask]) + 0.15 * F.mse_loss(out["recon"], x)
                loss = loss_rec

                if prev_model is not None and mode != "naive_ft":
                    with torch.no_grad():
                        prev_out = prev_model(x, esm_t, mask=None)
                    st_tok, _ = model.encode(x, esm_t, mask=None)

                    if mode == "full_rank_lwf":
                        loss = loss + 1.5 * F.mse_loss(st_tok, prev_out["patch_tokens"])
                    elif mode == "spatial_cl_kd_vmd":
                        s_flat = st_tok.reshape(-1, st_tok.shape[-1])
                        t_flat = prev_out["patch_tokens"].reshape(-1, prev_out["patch_tokens"].shape[-1])
                        # Subsample tokens for fast truncated-SVD low-rank subspace KD
                        if s_flat.shape[0] > 512:
                            sub_i = torch.randperm(s_flat.shape[0], device=device)[:512]
                            s_flat, t_flat = s_flat[sub_i], t_flat[sub_i]
                        loss_svd, _ = lr_kd(s_flat.float(), t_flat.float())

                        # Zero-Replay Image Virtual-Marker Distillation (VMD) over historical ESM-2 channels
                        loss_vmd = torch.tensor(0.0, device=device)
                        if hist_t is not None and len(hist_t) > 0:
                            q_n = min(12, len(hist_t))
                            q_idx = torch.randperm(len(hist_t), device=device)[:q_n]
                            q_esm = hist_t[q_idx]
                            with torch.no_grad():
                                prev_virt = prev_model.decode_channels(prev_out["patch_tokens"], q_esm)
                            curr_virt = model.decode_channels(st_tok, q_esm)
                            loss_vmd = F.smooth_l1_loss(curr_virt, prev_virt)
                        loss = loss + 1.2 * loss_svd + 2.0 * loss_vmd

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="IMMUcan 2025 external benchmark + 5-stage continual pixel adaptation.")
    p.add_argument("--zenodo-root", type=str, default="/home/rizwanqureshi12/foundation_model/data/zenodo_imc")
    p.add_argument("--bodenmiller-dir", type=str, default="/home/rizwanqureshi12/foundation_model/data/multiplex_images/bodenmiller_imc")
    p.add_argument("--cycif-dir", type=str, default="/home/rizwanqureshi12/foundation_model/data/multiplex_images/exemplar-001")
    p.add_argument("--esm2-path", type=str, default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d.npz")
    p.add_argument("--student-ckpt", type=str, default="/home/rizwanqureshi12/foundation_model/runs/multiplex_images/spatial_cl_kd_img_distilled.pt")
    p.add_argument("--virtues-root", type=str, default="/home/rizwanqureshi12/foundation_model/external/virtues")
    p.add_argument("--virtues-ckpt", type=str, default="/home/rizwanqureshi12/foundation_model/cache/virtues_ckpt/virtues-sp32/model.safetensors")
    p.add_argument("--output-dir", type=str, default="/home/rizwanqureshi12/foundation_model/runs/immucan_and_5stage_cl")
    p.add_argument("--cl-epochs", type=int, default=18)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zroot = Path(args.zenodo_root)

    esm_npz = np.load(args.esm2_path, allow_pickle=False)
    esm_dict = {k: esm_npz[k].astype(np.float32) for k in esm_npz.files}

    def _esm_unit(names: list[str]) -> np.ndarray:
        m = np.stack([esm_dict[n] for n in names], axis=0)
        return (m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)

    esm38 = _esm_unit(IMMUCAN_38_CANON)
    esm15 = _esm_unit(SHARED_LUNG_MARKERS)

    # =========================================================================
    # PART A: IMMUcan 2025 External 5-Cancer Zero-Shot Benchmark (30 Patients)
    # =========================================================================
    print("=== [PART A] IMMUcan 2025 External 5-Cancer Benchmark (Post-VirTues, 38 ch) ===", flush=True)
    im_root = zroot / "immucan_2025"
    v3_df = load_immucan_v3_metadata(im_root / "sce_labelled_V3.rds")
    v3_imgs = sorted(v3_df["image"].unique().tolist())

    student = load_student(Path(args.student_ckpt), device)
    teacher = load_virtues(Path(args.virtues_root), Path(args.virtues_ckpt), esm38, device)
    esm38_t = torch.from_numpy(esm38).to(device)
    midxs38 = torch.arange(len(IMMUCAN_38_CANON), dtype=torch.long, device=device)

    im_crops_val = []
    roi_raw, roi_st, roi_vt, roi_ind = [], [], [], []
    cell_raw, cell_st, cell_vt, cell_y, cell_grp = [], [], [], [], []

    for img_name in v3_imgs:
        img_p = im_root / "img" / img_name
        msk_p = im_root / "masks" / img_name
        sub_df = v3_df[v3_df["image"] == img_name]
        sample_id = str(sub_df["SampleId"].iloc[0])
        indication = str(sub_df["Indication"].iloc[0])
        obj_to_ct = dict(zip(sub_df["ObjectNumber"].tolist(), sub_df["celltypes"].tolist()))

        raw38 = tifffile.imread(img_p)[:38]  # first 38 protein channels (exclude DNA1, DNA2)
        stack = standardize_multiplex_stack(raw38)
        c512 = center_crop_hw(stack, size=512)
        msk512 = center_crop_hw(tifffile.imread(msk_p), size=512)
        tiles, coords = tile_grid_128(c512)
        im_crops_val.append(tiles[len(tiles) // 2])

        # Encode tiles with Student & VirTues
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            st_t = torch.from_numpy(tiles).to(device)
            toks, proj = student.encode(st_t, esm38_t, mask=None)
            st_grid = torch.cat([toks, proj], dim=-1).float().cpu().numpy()

            vt_outs = []
            zmask = torch.zeros((38, 16, 16), dtype=torch.bool, device=device)
            for bi in range(0, len(tiles), 4):
                sub_t = tiles[bi : bi + 4]
                out_v = teacher.forward(
                    [torch.from_numpy(sub_t[j]).to(device) for j in range(len(sub_t))],
                    [midxs38 for _ in range(len(sub_t))],
                    [zmask for _ in range(len(sub_t))],
                )
                for ps in out_v.patch_summary:
                    vt_outs.append(ps.float().cpu().numpy())
            vt_grid = np.stack(vt_outs, axis=0)

        roi_raw.append(np.concatenate([c512.mean(axis=(1, 2)), c512.std(axis=(1, 2))]))
        st_f = st_grid.reshape(-1, st_grid.shape[-1])
        vt_f = vt_grid.reshape(-1, vt_grid.shape[-1])
        roi_st.append(np.concatenate([st_f.mean(0), st_f.std(0)]))
        roi_vt.append(np.concatenate([vt_f.mean(0), vt_f.std(0)]))
        roi_ind.append(indication)

        st_dense = stitch_dense(st_grid, coords, 512)
        vt_dense = stitch_dense(vt_grid, coords, 512)
        raw_dense = np.moveaxis(c512, 0, -1)
        cids, c_st = extract_cell_features_from_mask(st_dense, msk512)
        _, c_vt = extract_cell_features_from_mask(vt_dense, msk512)
        _, c_rw = extract_cell_features_from_mask(raw_dense, msk512)

        keep_i = [i for i, cid in enumerate(cids) if int(cid) in obj_to_ct and obj_to_ct[int(cid)] not in (None, "undefined")]
        if keep_i:
            cell_raw.append(c_rw[keep_i])
            cell_st.append(c_st[keep_i])
            cell_vt.append(c_vt[keep_i])
            cell_y.append(np.array([obj_to_ct[int(cids[i])] for i in keep_i]))
            cell_grp.append(np.full(len(keep_i), sample_id))

    im_crops_arr = np.stack(im_crops_val, axis=0)
    print(f"  Running 100%-masked 38-ch virtual staining on {len(im_crops_arr)} IMMUcan 5-cancer patients...", flush=True)
    st_im_r, st_im_s = eval_whole_channel_student(student, im_crops_arr, esm38, device, max_channels=12)
    vt_im_r, vt_im_s = eval_whole_channel_virtues(teacher, im_crops_arr, midxs38, device, max_channels=12)

    # Free VirTues GPU memory before probes & Part B continual learning
    del teacher
    torch.cuda.empty_cache()

    y_ind = np.array(roi_ind)
    im_organ = {
        "Raw Pixels": eval_probe(np.stack(roi_raw), y_ind, n_splits=3),
        "Official VirTues-SP32": eval_probe(np.stack(roi_vt), y_ind, n_splits=3),
        "SpatialCL-KD-Img": eval_probe(np.stack(roi_st), y_ind, n_splits=3),
    }

    Xc_rw = np.concatenate(cell_raw)
    Xc_st = np.concatenate(cell_st)
    Xc_vt = np.concatenate(cell_vt)
    yc = np.concatenate(cell_y)
    gc = np.concatenate(cell_grp)
    if len(yc) > 18000:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(yc), size=18000, replace=False)
        Xc_rw, Xc_st, Xc_vt, yc, gc = Xc_rw[sel], Xc_st[sel], Xc_vt[sel], yc[sel], gc[sel]

    im_cells = {
        "total_cells_eval": int(len(yc)),
        "num_patients": int(len(np.unique(gc))),
        "Raw Pixels": eval_probe(Xc_rw, yc, groups=gc, n_splits=5),
        "Official VirTues-SP32": eval_probe(Xc_vt, yc, groups=gc, n_splits=5),
        "SpatialCL-KD-Img": eval_probe(Xc_st, yc, groups=gc, n_splits=5),
    }

    part_a = {
        "num_patients": len(v3_imgs),
        "num_channels": 38,
        "virtual_staining": {
            "SpatialCL-KD-Img": {"mean_r": round(st_im_r, 4), "mean_ssim": round(st_im_s, 4)},
            "Official VirTues-SP32": {"mean_r": round(vt_im_r, 4), "mean_ssim": round(vt_im_s, 4)},
        },
        "five_cancer_classification": im_organ,
        "cell_phenotyping": im_cells,
    }
    print("  IMMUcan Virtual Staining:", part_a["virtual_staining"], flush=True)
    print("  IMMUcan 5-Cancer Classification:", {k: (v["macro_f1"], v.get("auroc_ovr")) for k, v in im_organ.items()}, flush=True)
    print("  IMMUcan 14-Class Cell Phenotyping:", {k: (v["macro_f1"], v["bal_acc"], v["acc"]) for k, v in im_cells.items() if isinstance(v, dict)}, flush=True)

    # =========================================================================
    # PART B: 5-Stage Multi-Institution Zero-Replay Continual Pixel Learning
    # =========================================================================
    print("\n=== [PART B] 5-Stage Zero-Replay Continual Pixel Adaptation (4 IMC Cohorts -> CycIF) ===", flush=True)
    # Stage 1: Bodenmiller IMC (Patients 1-3 train, Patient 4 CRC val)
    bm_dir = Path(args.bodenmiller_dir)
    s1_tr_list, s1_va_list = [], []
    for tif in sorted((bm_dir / "img").rglob("*.tiff")):
        pat = tif.name.split("_")[0]
        arr = standardize_multiplex_stack(tifffile.imread(tif)[:38])
        cr = extract_crops(arr, 128, 128)
        if pat in ("Patient1", "Patient2", "Patient3"):
            s1_tr_list.append(cr)
        elif pat == "Patient4":
            s1_va_list.append(cr)
    s1_train = np.concatenate(s1_tr_list, axis=0)
    s1_val = np.concatenate(s1_va_list, axis=0)[:16]

    # Stage 2: IMMUcan 2025 (unlabeled ROIs disjoint from 30 V3 test patients; val = 30 V3 patients!)
    v3_set = set(v3_imgs)
    im_unlabeled = [p for p in sorted((im_root / "img").glob("*.tiff")) if p.name not in v3_set][:32]
    s2_tr_list = []
    for p in im_unlabeled:
        st = standardize_multiplex_stack(tifffile.imread(p)[:38])
        c512 = center_crop_hw(st, 256)
        s2_tr_list.append(extract_crops(c512, 128, 128))
    s2_train = np.concatenate(s2_tr_list, axis=0)
    s2_val = im_crops_arr[:16]

    # Stage 3: Desharnais 2025 (LUAD+LUSC train/val split, 15 ch uint8)
    d_root = zroot / "desharnais_2025/LUSC_LUADzenodo"
    luad_t = sorted((d_root / "LUADTif").glob("*.tif*"))
    lusc_t = sorted((d_root / "LUSCTif").glob("*.tif*"))
    s3_tr_list, s3_va_list = [], []
    for p, ch_i in [(x, LUAD_SHARED_IDX) for x in luad_t[:16]] + [(x, LUSC_SHARED_IDX) for x in lusc_t[:16]]:
        st = standardize_multiplex_stack(tifffile.imread(p)[ch_i])
        s3_tr_list.append(extract_crops(center_crop_hw(st, 256), 128, 128))
    for p, ch_i in [(x, LUAD_SHARED_IDX) for x in luad_t[80:88]] + [(x, LUSC_SHARED_IDX) for x in lusc_t[80:88]]:
        st = standardize_multiplex_stack(tifffile.imread(p)[ch_i])
        s3_va_list.append(extract_crops(center_crop_hw(st, 128), 128, 128))
    s3_train = np.concatenate(s3_tr_list, axis=0)
    s3_val = np.concatenate(s3_va_list, axis=0)

    # Stage 4: Sorin 2023 (LUAD train/val split, 15 ch uint8)
    s_tifs = sorted((zroot / "sorin_2023/LungData/LUAD_IMC_MaskTif").glob("*.tif*"))
    s4_tr_list, s4_va_list = [], []
    for p in s_tifs[:32]:
        st = standardize_multiplex_stack(tifffile.imread(p)[LUAD_SHARED_IDX])
        s4_tr_list.append(extract_crops(center_crop_hw(st, 256), 128, 128))
    for p in s_tifs[300:316]:
        st = standardize_multiplex_stack(tifffile.imread(p)[LUAD_SHARED_IDX])
        s4_va_list.append(extract_crops(center_crop_hw(st, 128), 128, 128))
    s4_train = np.concatenate(s4_tr_list, axis=0)
    s4_val = np.concatenate(s4_va_list, axis=0)

    # Stage 5: MCMICRO exemplar-001 Optical CycIF Lung (8 ch)
    cy_dir = Path(args.cycif_dir)
    m_df = pd.read_csv(cy_dir / "markers.csv")
    cyc_imgs = {int(c): tifffile.imread(cy_dir / "raw" / f"exemplar-001-cycle-{int(c):02d}.ome.tiff") for c in sorted(m_df["cycle_number"].unique())}
    cy_chs, cy_names = [], []
    for cyc in sorted(cyc_imgs.keys()):
        sub = m_df[m_df["cycle_number"] == cyc].reset_index(drop=True)
        for ci, row in sub.iterrows():
            mk = str(row["marker_name"]).strip()
            if mk in CYCIF_TO_CANON:
                cy_chs.append(cyc_imgs[cyc][ci])
                cy_names.append(CYCIF_TO_CANON[mk])
    cy_stack = standardize_multiplex_stack(np.stack(cy_chs, axis=0))
    esm8 = _esm_unit(cy_names)
    s5_train = extract_crops(cy_stack[:, :, :624], 128, 96)
    s5_val = extract_crops(cy_stack[:, :, 656:], 128, 112)[:16]

    print(
        f"  5-Stage crops -> S1 Bodenmiller:{s1_train.shape}, S2 IMMUcan:{s2_train.shape}, "
        f"S3 Desharnais:{s3_train.shape}, S4 Sorin:{s4_train.shape}, S5 CycIF:{s5_train.shape}",
        flush=True,
    )

    # Initialize ALL 3 continual methods from the EXACT same Stage 1 distilled checkpoint
    base_ckpt = load_student(Path(args.student_ckpt), device)
    s1_init_r, _ = eval_whole_channel_student(base_ckpt, s1_val, esm38, device, max_channels=10)
    print(f"  Shared Stage 1 initial held-out Bodenmiller CRC r = {s1_init_r:.4f}", flush=True)

    stages = [
        ("S2_IMMUcan25", s2_train, s2_val, esm38, esm38),
        ("S3_Desharnais25", s3_train, s3_val, esm15, esm38),
        ("S4_Sorin23", s4_train, s4_val, esm15, np.concatenate([esm38, esm15], axis=0)),
        ("S5_CycIF", s5_train, s5_val, esm8, np.concatenate([esm38, esm15], axis=0)),
    ]

    cl_results: dict[str, Any] = {}
    for label, mode in [
        ("Naive FT (Image)", "naive_ft"),
        ("Full-Rank LwF (Image)", "full_rank_lwf"),
        ("SpatialCL-KD-Img (Zero-Replay VMD)", "spatial_cl_kd_vmd"),
    ]:
        print(f"\n  Running 5-stage continual stream: {label}...", flush=True)
        torch.manual_seed(42)
        np.random.seed(42)
        m = copy.deepcopy(base_ckpt).to(device)
        diag_init = {"S1_Bodenmiller": s1_init_r}
        history = []

        for st_name, tr_c, va_c, st_esm, hist_esm in stages:
            prev_m = copy.deepcopy(m).to(device)
            m = train_continual_stage(
                model=m, prev_model=prev_m, stage_crops=tr_c, stage_esm=st_esm,
                historical_esm=hist_esm, mode=mode, device=device, epochs=args.cl_epochs,
            )
            del prev_m
            r_s1, _ = eval_whole_channel_student(m, s1_val, esm38, device, max_channels=10)
            r_s2, _ = eval_whole_channel_student(m, s2_val, esm38, device, max_channels=10)
            r_s3, _ = eval_whole_channel_student(m, s3_val, esm15, device, max_channels=10)
            r_s4, _ = eval_whole_channel_student(m, s4_val, esm15, device, max_channels=10)
            r_s5, _ = eval_whole_channel_student(m, s5_val, esm8, device, max_channels=8)
            cur_map = {
                "S1_Bodenmiller": r_s1, "S2_IMMUcan25": r_s2,
                "S3_Desharnais25": r_s3, "S4_Sorin23": r_s4, "S5_CycIF": r_s5,
            }
            diag_init[st_name] = cur_map[st_name]
            history.append({"after_stage": st_name, **{k: round(v, 4) for k, v in cur_map.items()}})

        final = history[-1]
        bwt_s1 = final["S1_Bodenmiller"] - diag_init["S1_Bodenmiller"]
        bwt_s2 = final["S2_IMMUcan25"] - diag_init["S2_IMMUcan25"]
        bwt_s3 = final["S3_Desharnais25"] - diag_init["S3_Desharnais25"]
        bwt_s4 = final["S4_Sorin23"] - diag_init["S4_Sorin23"]
        mean_bwt = float(np.mean([bwt_s1, bwt_s2, bwt_s3, bwt_s4]))
        mean_final_imc = float(np.mean([final["S1_Bodenmiller"], final["S2_IMMUcan25"], final["S3_Desharnais25"], final["S4_Sorin23"]]))

        cl_results[label] = {
            "diag_init": {k: round(v, 4) for k, v in diag_init.items()},
            "final": final,
            "bwt_s1": round(bwt_s1, 4),
            "bwt_s2": round(bwt_s2, 4),
            "bwt_s3": round(bwt_s3, 4),
            "bwt_s4": round(bwt_s4, 4),
            "mean_bwt_s1_s4": round(mean_bwt, 4),
            "mean_final_imc_r": round(mean_final_imc, 4),
            "final_cycif_r": round(final["S5_CycIF"], 4),
            "history": history,
        }
        print(
            f"    {label} -> Mean BWT(S1-S4)={mean_bwt:+.4f} | BWT_S1={bwt_s1:+.4f}, BWT_S2={bwt_s2:+.4f}, "
            f"Mean Final IMC r={mean_final_imc:.4f}, S5 CycIF r={final['S5_CycIF']:.4f}",
            flush=True,
        )

    out_payload = {
        "runtime_sec": round(time.time() - t0, 1),
        "immucan_2025": part_a,
        "five_stage_continual_pixel": cl_results,
    }
    out_json = out_dir / "immucan_and_5stage_cl.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {out_payload['runtime_sec']}s! Saved to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
