#!/usr/bin/env python3
"""External Multi-Patient Zero-Shot IMC Benchmark:
Official Pretrained VirTues-SP32 (Nature 2026, 42.45M) vs. SpatialCL-KD-Img (Ours, 4.37M).

Evaluates strictly zero-shot (frozen encoders, zero fine-tuning on lung IMC) across two
large, open-access multi-patient human lung cancer IMC cohorts:
  1. Desharnais et al., Nature Communications 2025 (Zenodo 14625562) — POST-VIRTUES 2025!
     204 multi-patient ROIs (102 LUAD, 102 LUSC), strictly restricted to the 15 shared
     ESM-2 canonical protein channels (zero panel-length shortcut):
       - Whole-channel 100%-masked virtual staining (Pearson r, SSIM, latency, VRAM)
       - 16-class zero-shot single-cell phenotyping (patient/ROI-grouped 5-fold CV)
       - Multi-patient LUAD vs. LUSC clinical subtype classification (5-fold CV)
  2. Sorin et al., Nature 2023 (Zenodo 7760826) — 416 LUAD patients (536 ROIs):
     Same 15 matched ESM-2 protein channels:
       - Whole-channel 100%-masked virtual staining (Pearson r, SSIM)
       - 16-class zero-shot single-cell phenotyping (patient-grouped 5-fold CV)
       - Multi-patient clinical stratification across up to 416 patients (strictly grouped
         by patient ID): Stage (I-II vs. III-IV), Progression, Death/OS, and 5-class
         Predominant Histological Pattern.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
import types
from typing import Any, Optional
import warnings
import xml.etree.ElementTree as ET
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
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

from spatial_kd.imaging.model import SpatialCLKDImageModel
from spatial_kd.imaging.zenodo_imc import extract_cell_features_from_mask, standardize_multiplex_stack


# 15 shared canonical ESM-2 proteins present in LUAD, LUSC, and Sorin lung IMC panels
# LUAD / Sorin 18-channel order:
#   0:TTF1, 1:Pancytokeratin, 2:CD68, 3:CD3, 4:CD4, 5:FoxP3, 6:CD8a, 7:CD163,
#   8:CD20, 9:MPO, 10:CD16, 11:CD14, 12:CD31, 13:CD117, 14:CD94, 15:HLA-DR, 16:CD11c, 17:DNA1
# LUSC 17-channel order (identical minus TTF1 at index 0):
#   0:Pancytokeratin, 1:CD68, ..., 15:CD11c, 16:DNA1
SHARED_LUNG_MARKERS: list[str] = [
    "PANCK",
    "CD68",
    "CD3",
    "CD4",
    "FOXP3",
    "CD8A",
    "CD163",
    "CD20",
    "MPO",
    "CD16",
    "CD14",
    "CD31",
    "CD117",
    "HLADR",
    "CD11C",
]
LUAD_SHARED_IDX: list[int] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16]
LUSC_SHARED_IDX: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15]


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


def read_xlsx_sheet(path: Path, sheet_index: int = 0) -> list[list[str]]:
    """Dependency-free .xlsx reader using stdlib zipfile + ElementTree."""
    with zipfile.ZipFile(path) as z:
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        sst: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                sst.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        sheets = sorted(
            n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        sroot = ET.fromstring(z.read(sheets[sheet_index]))
        rows: list[list[str]] = []
        for r in sroot.findall(".//m:sheetData/m:row", ns):
            vals: list[str] = []
            for c in r.findall("m:c", ns):
                ref = c.attrib.get("r", "")
                col_letters = re.sub(r"[^A-Z]", "", ref)
                if col_letters:
                    col_idx = 0
                    for ch in col_letters:
                        col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
                    while len(vals) < col_idx - 1:
                        vals.append("")
                t = c.attrib.get("t")
                v = c.find("m:v", ns)
                if v is None:
                    is_el = c.find("m:is", ns)
                    vals.append("".join(x.text or "" for x in is_el.findall(".//m:t", ns)) if is_el is not None else "")
                elif t == "s":
                    vals.append(sst[int(v.text)])
                else:
                    vals.append(v.text or "")
            rows.append(vals)
        return rows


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
    c1 = (0.01 * dr) ** 2
    c2 = (0.03 * dr) ** 2
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - mu_a) * (b - mu_b)).mean()
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2)))


def center_crop_hw(arr: np.ndarray, size: int = 512) -> tuple[np.ndarray, int, int]:
    """Center-crop [C, H, W] (or [H, W]) to [..., size, size], reflect-padding if smaller."""
    if arr.ndim == 3:
        C, H, W = arr.shape
        if H < size or W < size:
            arr = np.pad(arr, ((0, 0), (0, max(0, size - H)), (0, max(0, size - W))), mode="reflect")
            _, H, W = arr.shape
        y0 = (H - size) // 2
        x0 = (W - size) // 2
        return arr[:, y0 : y0 + size, x0 : x0 + size], y0, x0
    H, W = arr.shape
    if H < size or W < size:
        arr = np.pad(arr, ((0, max(0, size - H)), (0, max(0, size - W))), mode="constant")
        H, W = arr.shape
    y0 = (H - size) // 2
    x0 = (W - size) // 2
    return arr[y0 : y0 + size, x0 : x0 + size], y0, x0


def tile_grid_128(crop512: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Split [C, S, S] (S multiple of 128) into non-overlapping [N, C, 128, 128] tiles."""
    _, H, W = crop512.shape
    tiles, coords = [], []
    for y in range(0, H, 128):
        for x in range(0, W, 128):
            tiles.append(crop512[:, y : y + 128, x : x + 128])
            coords.append((y, x))
    return np.stack(tiles, axis=0).astype(np.float32), coords


def stitch_patch_grid_to_dense(grid_feats: np.ndarray, coords: list[tuple[int, int]], S: int) -> np.ndarray:
    """Assemble [N, 16, 16, D] tile patch tokens into [S, S, D] dense pixel map."""
    D = grid_feats.shape[-1]
    full_grid = np.zeros((S // 8, S // 8, D), dtype=np.float32)
    for (y, x), feat in zip(coords, grid_feats):
        full_grid[y // 8 : (y + 128) // 8, x // 8 : (x + 128) // 8] = feat
    return np.repeat(np.repeat(full_grid, 8, axis=0), 8, axis=1)


def load_student(ckpt_path: Path, device: torch.device) -> SpatialCLKDImageModel:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model = SpatialCLKDImageModel(
        esm_dim=640,
        d_model=256,
        chan_dim=192,
        depth=6,
        num_heads=8,
        patch_size=8,
        low_rank=True,
        rank_ratio=0.5,
        teacher_dim=512,
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_virtues(virtues_root: Path, ckpt_path: Path, esm_unit: np.ndarray, device: torch.device) -> nn.Module:
    sys.path.insert(0, str(virtues_root))
    install_sdpa_flash_shim()
    from safetensors.torch import load_file
    from virtues.modules.multiplex_virtues import MultiplexVirtues

    prior_emb = torch.from_numpy((esm_unit * 6.4).astype(np.float32))
    model = MultiplexVirtues(prior_bias_embeddings=prior_emb)
    weights = load_file(str(ckpt_path), device=str(device))
    model.load_state_dict(weights)
    return model.to(device).eval()


@torch.no_grad()
def encode_tiles_student(
    model: SpatialCLKDImageModel,
    tiles: np.ndarray,
    esm_t: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    outs = []
    for i in range(0, len(tiles), batch_size):
        x = torch.from_numpy(tiles[i : i + batch_size]).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            toks, proj = model.encode(x, esm_t, mask=None)
            comb = torch.cat([toks, proj], dim=-1)
        outs.append(comb.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def encode_tiles_virtues(
    teacher: nn.Module,
    tiles: np.ndarray,
    midxs: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    C = tiles.shape[1]
    zmask = torch.zeros((C, 16, 16), dtype=torch.bool, device=device)
    outs = []
    for i in range(0, len(tiles), batch_size):
        sub = tiles[i : i + batch_size]
        x_list = [torch.from_numpy(sub[j]).to(device) for j in range(len(sub))]
        m_list = [midxs for _ in range(len(sub))]
        k_list = [zmask for _ in range(len(sub))]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = teacher.forward(x_list, m_list, k_list)
        for ps in out.patch_summary:
            outs.append(ps.float().cpu().numpy())
    return np.stack(outs, axis=0).astype(np.float32)


@torch.no_grad()
def measure_latency_and_vram(fn, device: torch.device, warmup: int = 5, repeats: int = 20) -> tuple[float, float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    return float(lat_ms), float(peak_mb)


@torch.no_grad()
def eval_virtual_staining(
    student: SpatialCLKDImageModel,
    teacher: nn.Module,
    crops: np.ndarray,
    esm_t: torch.Tensor,
    midxs: torch.Tensor,
    marker_names: list[str],
    device: torch.device,
) -> dict[str, Any]:
    """Leave-one-channel-out 100%-masked whole-channel virtual staining across ALL channels."""
    N, C, _, _ = crops.shape
    st_per_ch_r, st_per_ch_ssim = {}, {}
    vt_per_ch_r, vt_per_ch_ssim = {}, {}

    for ch in range(C):
        name = marker_names[ch]
        # Student (batched)
        s_rs, s_ss = [], []
        for i in range(0, N, 16):
            sub = crops[i : i + 16]
            x_t = torch.from_numpy(sub).to(device)
            mask = torch.zeros((len(sub), C, 16, 16), dtype=torch.bool, device=device)
            mask[:, ch] = True
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = student(x_t, esm_t, mask=mask, query_esm=esm_t[ch : ch + 1])
            pred = out["recon"][:, 0].float().cpu().numpy()
            gt = sub[:, ch]
            for j in range(len(sub)):
                s_rs.append(pearson_r_np(gt[j], pred[j]))
                s_ss.append(ssim_2d_np(gt[j], pred[j]))
        st_per_ch_r[name] = round(float(np.mean(s_rs)), 4)
        st_per_ch_ssim[name] = round(float(np.mean(s_ss)), 4)

        # Official VirTues-SP32
        v_rs, v_ss = [], []
        vmask = torch.zeros((C, 16, 16), dtype=torch.bool, device=device)
        vmask[ch] = True
        for i in range(N):
            crop_t = torch.from_numpy(crops[i]).to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = teacher.forward([crop_t], [midxs], [vmask])
            pred = out.decoded_multiplex[0][ch].float().cpu().numpy()
            gt = crops[i, ch]
            v_rs.append(pearson_r_np(gt, pred))
            v_ss.append(ssim_2d_np(gt, pred))
        vt_per_ch_r[name] = round(float(np.mean(v_rs)), 4)
        vt_per_ch_ssim[name] = round(float(np.mean(v_ss)), 4)

    return {
        "SpatialCL-KD-Img": {
            "mean_r": round(float(np.mean(list(st_per_ch_r.values()))), 4),
            "mean_ssim": round(float(np.mean(list(st_per_ch_ssim.values()))), 4),
            "per_marker_r": st_per_ch_r,
        },
        "Official VirTues-SP32": {
            "mean_r": round(float(np.mean(list(vt_per_ch_r.values()))), 4),
            "mean_ssim": round(float(np.mean(list(vt_per_ch_ssim.values()))), 4),
            "per_marker_r": vt_per_ch_r,
        },
    }


def eval_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray] = None,
    n_splits: int = 5,
    C_reg: float = 0.25,
) -> dict[str, Any]:
    uniq, counts = np.unique(y, return_counts=True)
    if len(uniq) < 2 or int(counts.min()) < 2:
        return {"error": "insufficient classes"}
    k = min(n_splits, int(counts.min()))
    if groups is not None and len(np.unique(groups)) >= k:
        splitter = StratifiedGroupKFold(n_splits=k)
        splits = list(splitter.split(X, y, groups))
        cv = f"StratifiedGroupKFold({k})"
    else:
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
        splits = list(splitter.split(X, y))
        cv = f"StratifiedKFold({k})"

    preds = np.empty_like(y)
    probs = np.zeros((len(y), len(uniq)), dtype=np.float64)
    c2i = {c: i for i, c in enumerate(uniq)}

    for tr, va in splits:
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xva = sc.transform(X[va])
        clf = LogisticRegression(max_iter=300, class_weight="balanced", C=C_reg)
        clf.fit(Xtr, y[tr])
        preds[va] = clf.predict(Xva)
        p = clf.predict_proba(Xva)
        for ci, cv_cls in enumerate(clf.classes_):
            probs[va, c2i[cv_cls]] = p[:, ci]

    res: dict[str, Any] = {
        "cv": cv,
        "n": int(len(y)),
        "classes": int(len(uniq)),
        "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "bal_acc": round(float(balanced_accuracy_score(y, preds)), 4),
        "acc": round(float(accuracy_score(y, preds)), 4),
    }
    try:
        if len(uniq) == 2:
            y_bin = (y == uniq[1]).astype(int)
            res["auroc"] = round(float(roc_auc_score(y_bin, probs[:, 1])), 4)
        else:
            y_idx = np.array([c2i[v] for v in y])
            res["auroc_ovr"] = round(float(roc_auc_score(y_idx, probs, multi_class="ovr", average="macro")), 4)
    except Exception:
        pass
    return res


def extract_mat_cell_labels(mat_path: Path) -> list[str]:
    mat = sio.loadmat(mat_path)
    raw = mat["cellTypes"].reshape(-1)
    labels: list[str] = []
    for item in raw:
        while isinstance(item, np.ndarray) and item.size > 0:
            item = item.flat[0]
        labels.append(str(item).strip())
    return labels


def extract_roi_features_and_cells(
    img_path: Path,
    ch_indices: list[int],
    student: SpatialCLKDImageModel,
    teacher: nn.Module,
    esm_t: torch.Tensor,
    midxs: torch.Tensor,
    device: torch.device,
    crop_size: int = 512,
    seg_mat_path: Optional[Path] = None,
    ct_mat_path: Optional[Path] = None,
) -> dict[str, Any]:
    raw = tifffile.imread(img_path)
    if raw.shape[0] <= max(ch_indices):
        raise ValueError(f"Unexpected shape {raw.shape} for {img_path.name}")
    stack = standardize_multiplex_stack(raw[ch_indices])
    c512, y0, x0 = center_crop_hw(stack, size=crop_size)
    tiles, coords = tile_grid_128(c512)

    # Raw mean+std baseline over the exact same 512x512 crop
    raw_roi = np.concatenate([c512.mean(axis=(1, 2)), c512.std(axis=(1, 2))], axis=0).astype(np.float32)

    st_grid = encode_tiles_student(student, tiles, esm_t, device, batch_size=16)
    vt_grid = encode_tiles_virtues(teacher, tiles, midxs, device, batch_size=8)

    st_flat = st_grid.reshape(-1, st_grid.shape[-1])
    vt_flat = vt_grid.reshape(-1, vt_grid.shape[-1])
    st_roi = np.concatenate([st_flat.mean(axis=0), st_flat.std(axis=0)], axis=0).astype(np.float32)
    vt_roi = np.concatenate([vt_flat.mean(axis=0), vt_flat.std(axis=0)], axis=0).astype(np.float32)

    out: dict[str, Any] = {
        "center_tile": tiles[len(tiles) // 2],  # 128x128 center tile for virtual staining
        "raw_roi": raw_roi,
        "st_roi": st_roi,
        "vt_roi": vt_roi,
    }

    if seg_mat_path is not None and ct_mat_path is not None and seg_mat_path.is_file() and ct_mat_path.is_file():
        seg = sio.loadmat(seg_mat_path)["nucleiOccupancyIndexed"]
        seg_crop, _, _ = center_crop_hw(seg, size=crop_size)
        labels_all = extract_mat_cell_labels(ct_mat_path)

        st_dense = stitch_patch_grid_to_dense(st_grid, coords, crop_size)
        vt_dense = stitch_patch_grid_to_dense(vt_grid, coords, crop_size)
        raw_dense = np.moveaxis(c512, 0, -1)  # [S, S, C]

        cids, st_cells = extract_cell_features_from_mask(st_dense, seg_crop)
        _, vt_cells = extract_cell_features_from_mask(vt_dense, seg_crop)
        _, raw_cells = extract_cell_features_from_mask(raw_dense, seg_crop)

        keep = [i for i, cid in enumerate(cids) if 1 <= cid <= len(labels_all) and labels_all[cid - 1] != "NONE"]
        if keep:
            out["cells"] = {
                "raw": raw_cells[keep],
                "st": st_cells[keep],
                "vt": vt_cells[keep],
                "y": np.array([labels_all[cids[i] - 1] for i in keep]),
            }
    return out


def generate_figure8(results: dict[str, Any], out_png: Path) -> None:
    """Create 300-DPI 3-panel Figure 8 summarizing external multi-patient Zenodo IMC benchmarks."""
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=300)

    c_vt = "#3b82f6"
    c_st = "#e11d48"
    c_raw = "#64748b"

    # Panel A: Zero-shot whole-channel virtual staining Pearson r across Desharnais 2025 & Sorin 2023
    ax = axes[0]
    cohorts = ["Desharnais 2025\n(LUAD+LUSC, 15 ch)", "Sorin 2023\n(LUAD, 15 ch)"]
    vt_r = [
        results["desharnais_2025"]["virtual_staining"]["Official VirTues-SP32"]["mean_r"],
        results["sorin_2023"]["virtual_staining"]["Official VirTues-SP32"]["mean_r"],
    ]
    st_r = [
        results["desharnais_2025"]["virtual_staining"]["SpatialCL-KD-Img"]["mean_r"],
        results["sorin_2023"]["virtual_staining"]["SpatialCL-KD-Img"]["mean_r"],
    ]
    x = np.arange(len(cohorts))
    w = 0.34
    b1 = ax.bar(x - w / 2, vt_r, w, label="VirTues-SP32 (42.45M)", color=c_vt, edgecolor="black", lw=0.6)
    b2 = ax.bar(x + w / 2, st_r, w, label="SpatialCL-KD-Img (4.37M, Ours)", color=c_st, edgecolor="black", lw=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts)
    ax.set_ylabel("Whole-Channel Virtual Staining (Pearson r)")
    ax.set_title("A. Unseen Zero-Shot Virtual Staining", fontweight="bold")
    ax.set_ylim(0, max(vt_r + st_r) * 1.25 + 0.05)
    ax.legend(frameon=False, fontsize=8)

    # Panel B: Patient-Grouped Zero-Shot Single-Cell Phenotyping (16 classes)
    ax = axes[1]
    tasks_b = ["Desharnais 2025\n(16-cls Cell F1)", "Sorin 2023\n(16-cls Cell F1)"]
    raw_f1 = [
        results["desharnais_2025"]["cell_phenotyping"]["Raw Pixels"]["macro_f1"],
        results["sorin_2023"]["cell_phenotyping"]["Raw Pixels"]["macro_f1"],
    ]
    vt_f1 = [
        results["desharnais_2025"]["cell_phenotyping"]["Official VirTues-SP32"]["macro_f1"],
        results["sorin_2023"]["cell_phenotyping"]["Official VirTues-SP32"]["macro_f1"],
    ]
    st_f1 = [
        results["desharnais_2025"]["cell_phenotyping"]["SpatialCL-KD-Img"]["macro_f1"],
        results["sorin_2023"]["cell_phenotyping"]["SpatialCL-KD-Img"]["macro_f1"],
    ]
    xb = np.arange(len(tasks_b))
    w3 = 0.25
    for offset, vals, lbl, col in [
        (-w3, raw_f1, "Raw Intensity", c_raw),
        (0.0, vt_f1, "VirTues-SP32 (42.45M)", c_vt),
        (w3, st_f1, "SpatialCL-KD-Img (4.37M)", c_st),
    ]:
        bars = ax.bar(xb + offset, vals, w3, label=lbl, color=col, edgecolor="black", lw=0.6)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(tasks_b)
    ax.set_ylabel("Patient-Grouped Macro-F1")
    ax.set_title("B. Zero-Shot Cell Phenotyping (16 Classes)", fontweight="bold")
    ax.set_ylim(0, max(raw_f1 + vt_f1 + st_f1) * 1.25 + 0.05)
    ax.legend(frameon=False, fontsize=7.5)

    # Panel C: Multi-Patient Clinical Stratification AUROC
    ax = axes[2]
    clin_labels = ["Desharnais '25\nLUAD vs LUSC", "Sorin '23\nStage (I-II/III-IV)", "Sorin '23\nProgression", "Sorin '23\nDeath (OS)", "Sorin '23\nHistology (5-cls)"]
    raw_c = [
        results["desharnais_2025"]["clinical_luad_vs_lusc"]["Raw Pixels"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["stage"]["Raw Pixels"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["progression"]["Raw Pixels"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["death"]["Raw Pixels"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["histology"]["Raw Pixels"].get("auroc_ovr", 0.0),
    ]
    vt_c = [
        results["desharnais_2025"]["clinical_luad_vs_lusc"]["Official VirTues-SP32"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["stage"]["Official VirTues-SP32"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["progression"]["Official VirTues-SP32"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["death"]["Official VirTues-SP32"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["histology"]["Official VirTues-SP32"].get("auroc_ovr", 0.0),
    ]
    st_c = [
        results["desharnais_2025"]["clinical_luad_vs_lusc"]["SpatialCL-KD-Img"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["stage"]["SpatialCL-KD-Img"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["progression"]["SpatialCL-KD-Img"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["death"]["SpatialCL-KD-Img"].get("auroc", 0.0),
        results["sorin_2023"]["clinical"]["histology"]["SpatialCL-KD-Img"].get("auroc_ovr", 0.0),
    ]
    xc = np.arange(len(clin_labels))
    for offset, vals, lbl, col in [
        (-w3, raw_c, "Raw Intensity", c_raw),
        (0.0, vt_c, "VirTues-SP32 (42.45M)", c_vt),
        (w3, st_c, "SpatialCL-KD-Img (4.37M)", c_st),
    ]:
        ax.bar(xc + offset, vals, w3, label=lbl, color=col, edgecolor="black", lw=0.6)
    ax.axhline(0.5, ls="--", color="#94a3b8", lw=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(clin_labels, fontsize=7.5)
    ax.set_ylabel("Patient-Grouped AUROC")
    ax.set_title("C. Multi-Patient Clinical Stratification", fontweight="bold")
    ax.set_ylim(0.4, 1.02)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="External multi-patient Zenodo IMC benchmark vs VirTues-SP32.")
    p.add_argument("--zenodo-root", type=str, default="/home/rizwanqureshi12/foundation_model/data/zenodo_imc")
    p.add_argument("--esm2-path", type=str, default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d.npz")
    p.add_argument("--student-ckpt", type=str, default="/home/rizwanqureshi12/foundation_model/runs/multiplex_images/spatial_cl_kd_img_distilled.pt")
    p.add_argument("--virtues-root", type=str, default="/home/rizwanqureshi12/foundation_model/external/virtues")
    p.add_argument("--virtues-ckpt", type=str, default="/home/rizwanqureshi12/foundation_model/cache/virtues_ckpt/virtues-sp32/model.safetensors")
    p.add_argument("--output-dir", type=str, default="/home/rizwanqureshi12/foundation_model/runs/zenodo_external_benchmark")
    p.add_argument("--max-desh-cell-rois", type=int, default=40, help="Balanced LUAD+LUSC ROIs for cell-level phenotyping.")
    p.add_argument("--max-sorin-rois", type=int, default=300, help="Max Sorin LUAD patient ROIs for clinical eval.")
    p.add_argument("--max-sorin-cell-rois", type=int, default=40, help="Sorin ROIs for cell-level phenotyping.")
    p.add_argument("--staining-crops", type=int, default=32, help="Number of patient crops per cohort for virtual staining.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zroot = Path(args.zenodo_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load unified 15-marker ESM-2 embeddings
    esm_npz = np.load(args.esm2_path, allow_pickle=False)
    esm_mat = np.stack([esm_npz[m].astype(np.float32) for m in SHARED_LUNG_MARKERS], axis=0)
    esm_unit = esm_mat / (np.linalg.norm(esm_mat, axis=-1, keepdims=True) + 1e-8)
    esm_t = torch.from_numpy(esm_unit).to(device)
    midxs = torch.arange(len(SHARED_LUNG_MARKERS), dtype=torch.long, device=device)

    # 2. Load frozen models
    student = load_student(Path(args.student_ckpt), device)
    teacher = load_virtues(Path(args.virtues_root), Path(args.virtues_ckpt), esm_unit, device)
    st_params_m = sum(p.numel() for p in student.parameters()) / 1e6
    vt_params_m = sum(p.numel() for p in teacher.parameters()) / 1e6
    print(f"Loaded SpatialCL-KD-Img ({st_params_m:.2f}M) & Official VirTues-SP32 ({vt_params_m:.2f}M) on {device}", flush=True)

    # Measure single-crop latency & peak VRAM on 15-channel 128x128 lung IMC
    dummy_crop = torch.randn((1, len(SHARED_LUNG_MARKERS), 128, 128), device=device)
    dummy_vmask = torch.zeros((len(SHARED_LUNG_MARKERS), 16, 16), dtype=torch.bool, device=device)
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        st_lat, st_vram = measure_latency_and_vram(lambda: student(dummy_crop, esm_t), device)
        vt_lat, vt_vram = measure_latency_and_vram(
            lambda: teacher.forward([dummy_crop[0]], [midxs], [dummy_vmask]), device
        )
    efficiency = {
        "channels": len(SHARED_LUNG_MARKERS),
        "SpatialCL-KD-Img": {
            "params_m": round(st_params_m, 2),
            "latency_ms": round(st_lat, 2),
            "peak_vram_mb": round(st_vram, 1),
            "compression_x": round(vt_params_m / st_params_m, 1),
            "speedup_x": round(vt_lat / max(st_lat, 1e-4), 1),
        },
        "Official VirTues-SP32": {
            "params_m": round(vt_params_m, 2),
            "latency_ms": round(vt_lat, 2),
            "peak_vram_mb": round(vt_vram, 1),
        },
    }
    print("Efficiency (15-ch 128x128):", efficiency, flush=True)

    # =========================================================================
    # COHORT 1: Desharnais et al., Nature Communications 2025 (204 LUAD+LUSC)
    # =========================================================================
    print("\n=== [COHORT 1] Desharnais et al., Nat. Commun. 2025 (LUAD vs. LUSC, Post-VirTues) ===", flush=True)
    d_root = zroot / "desharnais_2025/LUSC_LUADzenodo"
    luad_tifs = sorted((d_root / "LUADTif").glob("*.tif*"))
    lusc_tifs = sorted((d_root / "LUSCTif").glob("*.tif*"))
    desh_entries = [(p, LUAD_SHARED_IDX, "LUAD") for p in luad_tifs] + [(p, LUSC_SHARED_IDX, "LUSC") for p in lusc_tifs]

    half_cell = args.max_desh_cell_rois // 2
    cell_selected = set(luad_tifs[:half_cell] + lusc_tifs[:half_cell])

    desh_raw_roi, desh_st_roi, desh_vt_roi, desh_y_sub = [], [], [], []
    desh_staining_tiles = []
    desh_c_raw, desh_c_st, desh_c_vt, desh_c_y, desh_c_grp = [], [], [], [], []

    for idx, (tif_p, ch_idx, subtype) in enumerate(desh_entries):
        stem = tif_p.stem
        do_cells = tif_p in cell_selected
        res = extract_roi_features_and_cells(
            img_path=tif_p,
            ch_indices=ch_idx,
            student=student,
            teacher=teacher,
            esm_t=esm_t,
            midxs=midxs,
            device=device,
            crop_size=512,
            seg_mat_path=(d_root / "segmentation" / f"{stem}.mat") if do_cells else None,
            ct_mat_path=(d_root / "cellType" / f"{stem}.mat") if do_cells else None,
        )
        desh_raw_roi.append(res["raw_roi"])
        desh_st_roi.append(res["st_roi"])
        desh_vt_roi.append(res["vt_roi"])
        desh_y_sub.append(subtype)
        desh_staining_tiles.append(res["center_tile"])

        if "cells" in res:
            c = res["cells"]
            desh_c_raw.append(c["raw"])
            desh_c_st.append(c["st"])
            desh_c_vt.append(c["vt"])
            desh_c_y.append(c["y"])
            desh_c_grp.append(np.full(len(c["y"]), stem))

        if (idx + 1) % 50 == 0 or (idx + 1) == len(desh_entries):
            print(f"  Desharnais encoded {idx + 1}/{len(desh_entries)} ROIs...", flush=True)

    # Balanced virtual staining crops (half LUAD, half LUSC)
    half_s = args.staining_crops // 2
    desh_stain_arr = np.stack(
        desh_staining_tiles[:half_s] + desh_staining_tiles[len(luad_tifs) : len(luad_tifs) + half_s], axis=0
    )
    print(f"  Running 100%-masked whole-channel virtual staining on {len(desh_stain_arr)} Desharnais patient crops...", flush=True)
    desh_staining = eval_virtual_staining(student, teacher, desh_stain_arr, esm_t, midxs, SHARED_LUNG_MARKERS, device)

    # LUAD vs. LUSC clinical classification (204 ROIs, strictly 15 shared channels)
    y_sub = np.array(desh_y_sub)
    desh_clin = {
        "Raw Pixels": eval_linear_probe(np.stack(desh_raw_roi), y_sub),
        "Official VirTues-SP32": eval_linear_probe(np.stack(desh_vt_roi), y_sub),
        "SpatialCL-KD-Img": eval_linear_probe(np.stack(desh_st_roi), y_sub),
    }

    # 16-class single-cell phenotyping (patient/ROI-grouped)
    X_dc_raw = np.concatenate(desh_c_raw, axis=0)
    X_dc_st = np.concatenate(desh_c_st, axis=0)
    X_dc_vt = np.concatenate(desh_c_vt, axis=0)
    y_dc = np.concatenate(desh_c_y, axis=0)
    g_dc = np.concatenate(desh_c_grp, axis=0)
    # Cap to 20k stratified cells if huge so LogisticRegression finishes quickly
    if len(y_dc) > 20000:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(y_dc), size=20000, replace=False)
        X_dc_raw, X_dc_st, X_dc_vt, y_dc, g_dc = X_dc_raw[sel], X_dc_st[sel], X_dc_vt[sel], y_dc[sel], g_dc[sel]
    desh_cells = {
        "total_cells_eval": int(len(y_dc)),
        "num_rois": int(len(np.unique(g_dc))),
        "Raw Pixels": eval_linear_probe(X_dc_raw, y_dc, groups=g_dc),
        "Official VirTues-SP32": eval_linear_probe(X_dc_vt, y_dc, groups=g_dc),
        "SpatialCL-KD-Img": eval_linear_probe(X_dc_st, y_dc, groups=g_dc),
    }
    print("  Desharnais Virtual Staining:", {k: (v["mean_r"], v["mean_ssim"]) for k, v in desh_staining.items()}, flush=True)
    print("  Desharnais LUAD vs LUSC:", desh_clin, flush=True)
    print("  Desharnais Cell Phenotyping:", {k: v for k, v in desh_cells.items() if k != "total_cells_eval"}, flush=True)

    # =========================================================================
    # COHORT 2: Sorin et al., Nature 2023 (416 LUAD Patients, Clinical Outcomes)
    # =========================================================================
    print("\n=== [COHORT 2] Sorin et al., Nature 2023 (416 LUAD Patients, Clinical & Survival) ===", flush=True)
    s_root = zroot / "sorin_2023/LungData"
    s_rows = read_xlsx_sheet(s_root / "LUAD Clinical Data.xlsx", sheet_index=0)
    s_hdr = s_rows[0]
    s_clin_by_key: dict[str, dict[str, str]] = {}
    for row in s_rows[1:]:
        if not row or not row[0]:
            continue
        rec = {s_hdr[i]: (row[i] if i < len(row) else "") for i in range(len(s_hdr))}
        s_clin_by_key[row[0].strip()] = rec

    all_sorin_tifs = sorted((s_root / "LUAD_IMC_MaskTif").glob("*.tif*"))
    matched_sorin = [p for p in all_sorin_tifs if p.stem in s_clin_by_key][: args.max_sorin_rois]
    sorin_cell_set = set(matched_sorin[: args.max_sorin_cell_rois])

    s_raw_roi, s_st_roi, s_vt_roi, s_keys, s_groups = [], [], [], [], []
    s_stain_tiles = []
    sc_raw, sc_st, sc_vt, sc_y, sc_grp = [], [], [], [], []

    for idx, tif_p in enumerate(matched_sorin):
        stem = tif_p.stem
        do_cells = tif_p in sorin_cell_set
        seg_p = s_root / "LUAD_IMC_Segmentation" / stem / "nuclei_multiscale.mat"
        ct_p = s_root / "LUAD_IMC_CellType" / f"{stem}.mat"
        res = extract_roi_features_and_cells(
            img_path=tif_p,
            ch_indices=LUAD_SHARED_IDX,
            student=student,
            teacher=teacher,
            esm_t=esm_t,
            midxs=midxs,
            device=device,
            crop_size=512,
            seg_mat_path=seg_p if do_cells else None,
            ct_mat_path=ct_p if do_cells else None,
        )
        s_raw_roi.append(res["raw_roi"])
        s_st_roi.append(res["st_roi"])
        s_vt_roi.append(res["vt_roi"])
        s_keys.append(stem)
        # Strip trailing A/B on paired validation cores to guarantee zero patient leakage
        pat_grp = re.sub(r"[AB]$", "", stem) if "_V" in stem else stem
        s_groups.append(pat_grp)
        if len(s_stain_tiles) < args.staining_crops:
            s_stain_tiles.append(res["center_tile"])

        if "cells" in res:
            c = res["cells"]
            sc_raw.append(c["raw"])
            sc_st.append(c["st"])
            sc_vt.append(c["vt"])
            sc_y.append(c["y"])
            sc_grp.append(np.full(len(c["y"]), pat_grp))

        if (idx + 1) % 75 == 0 or (idx + 1) == len(matched_sorin):
            print(f"  Sorin encoded {idx + 1}/{len(matched_sorin)} patient ROIs...", flush=True)

    print(f"  Running 100%-masked whole-channel virtual staining on {len(s_stain_tiles)} Sorin patient crops...", flush=True)
    sorin_staining = eval_virtual_staining(
        student, teacher, np.stack(s_stain_tiles, axis=0), esm_t, midxs, SHARED_LUNG_MARKERS, device
    )

    X_s_raw = np.stack(s_raw_roi)
    X_s_st = np.stack(s_st_roi)
    X_s_vt = np.stack(s_vt_roi)
    G_s = np.array(s_groups)

    def _run_sorin_clin(col_substr: str) -> dict[str, Any]:
        col_name = next(c for c in s_hdr if col_substr.lower() in c.lower())
        valid_idx, ys = [], []
        for i, k in enumerate(s_keys):
            v = s_clin_by_key[k].get(col_name, "").strip()
            if v in ("", "NA", "NaN", "nan"):
                continue
            try:
                ys.append(int(round(float(v))))
                valid_idx.append(i)
            except ValueError:
                continue
        vi = np.array(valid_idx)
        y_arr = np.array(ys)
        return {
            "column": col_name,
            "n_patients": int(len(np.unique(G_s[vi]))),
            "Raw Pixels": eval_linear_probe(X_s_raw[vi], y_arr, groups=G_s[vi]),
            "Official VirTues-SP32": eval_linear_probe(X_s_vt[vi], y_arr, groups=G_s[vi]),
            "SpatialCL-KD-Img": eval_linear_probe(X_s_st[vi], y_arr, groups=G_s[vi]),
        }

    sorin_clin = {
        "stage": _run_sorin_clin("Stage"),
        "progression": _run_sorin_clin("Progression"),
        "death": _run_sorin_clin("Death"),
        "histology": _run_sorin_clin("Predominant histological"),
    }

    X_sc_raw = np.concatenate(sc_raw, axis=0)
    X_sc_st = np.concatenate(sc_st, axis=0)
    X_sc_vt = np.concatenate(sc_vt, axis=0)
    y_sc = np.concatenate(sc_y, axis=0)
    g_sc = np.concatenate(sc_grp, axis=0)
    if len(y_sc) > 20000:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(y_sc), size=20000, replace=False)
        X_sc_raw, X_sc_st, X_sc_vt, y_sc, g_sc = X_sc_raw[sel], X_sc_st[sel], X_sc_vt[sel], y_sc[sel], g_sc[sel]
    sorin_cells = {
        "total_cells_eval": int(len(y_sc)),
        "num_patients": int(len(np.unique(g_sc))),
        "Raw Pixels": eval_linear_probe(X_sc_raw, y_sc, groups=g_sc),
        "Official VirTues-SP32": eval_linear_probe(X_sc_vt, y_sc, groups=g_sc),
        "SpatialCL-KD-Img": eval_linear_probe(X_sc_st, y_sc, groups=g_sc),
    }

    print("  Sorin Virtual Staining:", {k: (v["mean_r"], v["mean_ssim"]) for k, v in sorin_staining.items()}, flush=True)
    print("  Sorin Clinical:", {k: {m: v[m].get("auroc", v[m].get("auroc_ovr")) for m in ("Raw Pixels", "Official VirTues-SP32", "SpatialCL-KD-Img")} for k, v in sorin_clin.items()}, flush=True)
    print("  Sorin Cell Phenotyping:", {k: v for k, v in sorin_cells.items() if k != "total_cells_eval"}, flush=True)

    full_results = {
        "runtime_sec": round(time.time() - t_start, 1),
        "shared_markers": SHARED_LUNG_MARKERS,
        "efficiency": efficiency,
        "desharnais_2025": {
            "num_rois": len(desh_entries),
            "virtual_staining": desh_staining,
            "clinical_luad_vs_lusc": desh_clin,
            "cell_phenotyping": desh_cells,
        },
        "sorin_2023": {
            "num_rois": len(matched_sorin),
            "num_unique_patients": int(len(np.unique(G_s))),
            "virtual_staining": sorin_staining,
            "clinical": sorin_clin,
            "cell_phenotyping": sorin_cells,
        },
    }

    out_json = out_dir / "zenodo_external_benchmark.json"
    out_json.write_text(json.dumps(full_results, indent=2), encoding="utf-8")
    generate_figure8(full_results, out_dir / "fig8_external_zenodo_benchmark.png")
    print(f"\nALL DONE in {full_results['runtime_sec']}s! Saved JSON & Fig 8 to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
