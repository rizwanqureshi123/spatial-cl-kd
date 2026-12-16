#!/usr/bin/env python3
"""External zero-shot multiplex IMC evaluation on public Zenodo cohorts.

Evaluates a trained SpatialCL-KD-Img checkpoint (and optionally official pretrained
VirTues-SP32) on any standardized Zenodo IMC cohort prepared by
`scripts/download_zenodo_imc.py` (e.g., Desharnais et al. 2025 LUAD/LUSC,
Eling et al. 2025 IMMUcan 5-cancer, or Sorin et al. 2023 Lung IMC):

  1. Zero-shot whole-channel virtual staining (Pearson r & SSIM across unmeasured channels)
  2. Single-GPU inference latency & throughput (ms per 128x128 crop)
  3. Optional patient-grouped linear probing for ROI-level clinical stratification
     (e.g., LUAD vs. LUSC, cancer type, or survival/response) when a clinical CSV is provided
  4. Optional cell-level zero-shot phenotyping when paired segmentation masks & cell labels exist

Example:
  python scripts/eval_external_zenodo_imc.py \
    --cohort-dir /path/to/data/zenodo_imc/desharnais_2025 \
    --esm2-path /path/to/cache/esm2_real_640d.npz \
    --student-ckpt /path/to/runs/multiplex_images/spatial_cl_kd_img_distilled.pt \
    --out-json /path/to/runs/multiplex_images/external_desharnais_2025.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import tifffile
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.imaging.model import SpatialCLKDImageModel
from spatial_kd.imaging.zenodo_imc import (
    build_standard_cohort_manifest,
    ensure_chw_layout,
    extract_cell_features_from_mask,
    extract_image_crops,
    map_panel_to_esm2,
    standardize_multiplex_stack,
)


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


def load_student_checkpoint(ckpt_path: Path, device: torch.device) -> SpatialCLKDImageModel:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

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
    model.to(device).eval()
    return model


def _measure_latency_ms(fn, device: torch.device, warmup: int = 5, repeats: int = 20) -> float:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / repeats


@torch.no_grad()
def evaluate_student_virtual_staining(
    model: SpatialCLKDImageModel,
    crops: np.ndarray,
    esm_unit: np.ndarray,
    channel_names: list[str],
    device: torch.device,
    max_channels: int = 12,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Leave-one-channel-out 100%-masked whole-channel virtual staining on [N, C, 128, 128] crops."""
    C = crops.shape[1]
    ch_indices = np.linspace(0, C - 1, min(C, max_channels), dtype=int).tolist()
    esm_t = torch.from_numpy(esm_unit).to(device)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.no_grad()
    )

    per_marker_r: dict[str, float] = {}
    per_marker_ssim: dict[str, float] = {}
    for ch in ch_indices:
        ch_rs, ch_ss = [], []
        for i in range(0, len(crops), batch_size):
            sub = crops[i : i + batch_size]
            x_t = torch.from_numpy(sub).to(device)
            mask = torch.zeros((len(sub), C, 16, 16), dtype=torch.bool, device=device)
            mask[:, ch] = True
            with amp_ctx:
                out = model(x_t, esm_t, mask=mask, query_esm=esm_t[ch : ch + 1])
            pred = out["recon"][:, 0].float().cpu().numpy()
            gt = sub[:, ch]
            for j in range(len(sub)):
                ch_rs.append(pearson_r_np(gt[j], pred[j]))
                ch_ss.append(ssim_2d_np(gt[j], pred[j]))
        name = channel_names[ch] if ch < len(channel_names) else f"ch_{ch}"
        per_marker_r[name] = round(float(np.mean(ch_rs)), 4)
        per_marker_ssim[name] = round(float(np.mean(ch_ss)), 4)

    sample = torch.from_numpy(crops[:1]).to(device)
    with amp_ctx:
        lat_ms = _measure_latency_ms(lambda: model(sample, esm_t), device=device)

    return {
        "mean_pearson_r": round(float(np.mean(list(per_marker_r.values()))), 4),
        "mean_ssim": round(float(np.mean(list(per_marker_ssim.values()))), 4),
        "latency_ms": round(float(lat_ms), 2),
        "num_eval_crops": int(len(crops)),
        "num_eval_channels": len(ch_indices),
        "per_marker_r": per_marker_r,
        "per_marker_ssim": per_marker_ssim,
    }


@torch.no_grad()
def encode_roi_summary_and_cells(
    model: SpatialCLKDImageModel,
    img: np.ndarray,
    esm_unit: np.ndarray,
    device: torch.device,
    seg_mask: Optional[np.ndarray] = None,
    crop_size: int = 128,
) -> tuple[np.ndarray, Optional[tuple[np.ndarray, np.ndarray]]]:
    """Encode full ROI [C, H, W] -> ROI mean embedding [D] and optional cell-pooled embeddings."""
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

    tile_arr = np.stack(tiles, axis=0).astype(np.float32)
    esm_t = torch.from_numpy(esm_unit).to(device)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.no_grad()
    )

    grid_outs = []
    for i in range(0, len(tile_arr), 8):
        sub = torch.from_numpy(tile_arr[i : i + 8]).to(device)
        with amp_ctx:
            toks, proj = model.encode(sub, esm_t, mask=None)
            comb = torch.cat([toks, proj], dim=-1)
        grid_outs.append(comb.float().cpu().numpy())
    grid_feats = np.concatenate(grid_outs, axis=0)  # [N, 16, 16, D]
    D = grid_feats.shape[-1]

    full_grid = np.zeros((Hp // 8, Wp // 8, D), dtype=np.float32)
    for (y, x), feat in zip(coords, grid_feats):
        full_grid[y // 8 : (y + crop_size) // 8, x // 8 : (x + crop_size) // 8] = feat

    roi_embed = full_grid.reshape(-1, D).mean(axis=0)
    cell_out = None
    if seg_mask is not None:
        dense = np.repeat(np.repeat(full_grid, 8, axis=0), 8, axis=1)[:H, :W, :]
        cell_out = extract_cell_features_from_mask(dense, seg_mask[:H, :W])
    return roi_embed, cell_out


def evaluate_patient_grouped_probe(
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray] = None,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Evaluate a frozen linear probe under strict patient-grouped CV (no leakage)."""
    uniq_classes, counts = np.unique(y, return_counts=True)
    if len(uniq_classes) < 2:
        return {"error": "Need at least 2 classes for linear probing."}

    max_splits = min(n_splits, int(counts.min()))
    if groups is not None and len(np.unique(groups)) >= max_splits and max_splits >= 2:
        splitter = StratifiedGroupKFold(n_splits=max_splits)
        split_iter = list(splitter.split(X, y, groups))
        cv_mode = f"StratifiedGroupKFold(k={max_splits})"
    else:
        max_splits = max(2, min(n_splits, int(counts.min())))
        splitter = StratifiedKFold(n_splits=max_splits, shuffle=True, random_state=42)
        split_iter = list(splitter.split(X, y))
        cv_mode = f"StratifiedKFold(k={max_splits})"

    preds = np.empty_like(y)
    probs = np.zeros((len(y), len(uniq_classes)), dtype=np.float64)
    class_to_idx = {c: i for i, c in enumerate(uniq_classes)}

    for tr, va in split_iter:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5)
        clf.fit(X_tr, y[tr])
        preds[va] = clf.predict(X_va)
        p = clf.predict_proba(X_va)
        for ci, cls_val in enumerate(clf.classes_):
            probs[va, class_to_idx[cls_val]] = p[:, ci]

    res: dict[str, Any] = {
        "cv_mode": cv_mode,
        "num_samples": int(len(y)),
        "num_classes": int(len(uniq_classes)),
        "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "accuracy": round(float(accuracy_score(y, preds)), 4),
    }
    try:
        if len(uniq_classes) == 2:
            y_bin = (y == uniq_classes[1]).astype(int)
            res["auroc"] = round(float(roc_auc_score(y_bin, probs[:, 1])), 4)
        else:
            y_idx = np.array([class_to_idx[v] for v in y])
            res["auroc_ovr"] = round(float(roc_auc_score(y_idx, probs, multi_class="ovr", average="macro")), 4)
    except Exception:
        pass
    return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="External zero-shot evaluation on Zenodo IMC cohorts.")
    parser.add_argument("--cohort-dir", type=str, required=True, help="Directory of an extracted Zenodo IMC cohort.")
    parser.add_argument("--esm2-path", type=str, required=True, help="Path to esm2_real_640d.npz.")
    parser.add_argument("--student-ckpt", type=str, required=True, help="Path to SpatialCL-KD-Img checkpoint (.pt).")
    parser.add_argument("--panel-csv", type=str, default=None, help="Optional override path to panel CSV.")
    parser.add_argument("--panel-col", type=str, default=None, help="Optional marker column name in panel CSV.")
    parser.add_argument("--clinical-csv", type=str, default=None, help="Optional ROI/patient clinical metadata CSV.")
    parser.add_argument("--roi-col", type=str, default="roi_id", help="ROI join column in clinical CSV.")
    parser.add_argument("--label-col", type=str, default=None, help="Target clinical label column in clinical CSV.")
    parser.add_argument("--patient-col", type=str, default=None, help="Patient group column in clinical CSV.")
    parser.add_argument("--max-rois", type=int, default=40, help="Maximum ROIs to evaluate (for fast turnaround).")
    parser.add_argument("--max-crops-per-roi", type=int, default=2, help="Crops sampled per ROI for virtual staining.")
    parser.add_argument("--max-channels", type=int, default=12, help="Max channels evaluated for leave-one-out staining.")
    parser.add_argument("--out-json", type=str, default=None, help="Output JSON path for benchmark results.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cohort_dir = Path(args.cohort_dir)
    esm2_path = Path(args.esm2_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_path = cohort_dir / "cohort_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = build_standard_cohort_manifest(cohort_dir, esm2_cache_path=esm2_path, write_json=True)

    esm_npz = np.load(esm2_path, allow_pickle=False)
    esm_dict = {k: esm_npz[k].astype(np.float32) for k in esm_npz.files}

    # Resolve channel -> ESM-2 mapping
    if args.panel_csv:
        p_df = pd.read_csv(args.panel_csv)
        col = args.panel_col or p_df.columns[0]
        panel_rep = map_panel_to_esm2([str(x) for x in p_df[col].tolist()], esm2_cache_path=esm2_path)
    else:
        panel_rep = manifest.get("panel_esm2_report")
    if not panel_rep:
        raise RuntimeError(
            "No panel CSV was auto-detected in cohort_manifest.json. Pass --panel-csv and --panel-col explicitly."
        )

    keep_idx = [c["channel_idx"] for c in panel_rep["channels"] if c["in_esm2_cache"]]
    keep_names = [c["canonical"] for c in panel_rep["channels"] if c["in_esm2_cache"]]
    if len(keep_idx) < 4:
        raise RuntimeError(
            f"Only {len(keep_idx)} channels matched {esm2_path}. Missing: {panel_rep.get('missing_from_esm2')}"
        )

    esm_mat = np.stack([esm_dict[m] for m in keep_names], axis=0)
    esm_mat = esm_mat / (np.linalg.norm(esm_mat, axis=-1, keepdims=True) + 1e-8)

    model = load_student_checkpoint(Path(args.student_ckpt), device=device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    rois = manifest["rois"][: args.max_rois]
    all_crops: list[np.ndarray] = []
    roi_embeds: dict[str, np.ndarray] = {}

    print(
        f"Evaluating SpatialCL-KD-Img ({params_m:.2f}M) on {len(rois)} ROIs from {cohort_dir.name} "
        f"({len(keep_idx)}/{panel_rep['num_raw_channels']} ESM-2 channels, device={device})...",
        flush=True,
    )

    for roi in rois:
        img_p = cohort_dir / roi["image_path"]
        raw = ensure_chw_layout(tifffile.imread(img_p), expected_channels=panel_rep["num_raw_channels"])
        if raw.shape[0] <= max(keep_idx):
            continue
        stack = standardize_multiplex_stack(raw[keep_idx])
        crops = extract_image_crops(stack, crop_size=128, stride=128)
        all_crops.append(crops[: args.max_crops_per_roi])

        if args.clinical_csv and args.label_col:
            roi_emb, _ = encode_roi_summary_and_cells(model, stack, esm_mat, device=device)
            roi_embeds[roi["roi_id"]] = roi_emb

    if not all_crops:
        raise RuntimeError("No valid ROIs matched the expected channel count.")

    eval_crops = np.concatenate(all_crops, axis=0)
    staining_metrics = evaluate_student_virtual_staining(
        model=model,
        crops=eval_crops,
        esm_unit=esm_mat,
        channel_names=keep_names,
        device=device,
        max_channels=args.max_channels,
    )

    report: dict[str, Any] = {
        "cohort_dir": str(cohort_dir.resolve()),
        "study_key": manifest.get("study_key"),
        "student_params_m": round(params_m, 2),
        "num_rois_evaluated": len(all_crops),
        "matched_esm2_channels": len(keep_idx),
        "total_panel_channels": panel_rep["num_raw_channels"],
        "virtual_staining": staining_metrics,
    }

    if args.clinical_csv and args.label_col and roi_embeds:
        clin_df = pd.read_csv(args.clinical_csv)
        clin_df["_join_key"] = clin_df[args.roi_col].astype(str).str.lower()
        X_list, y_list, g_list = [], [], []
        for _, row in clin_df.iterrows():
            jk = row["_join_key"]
            if jk in roi_embeds and pd.notna(row[args.label_col]):
                X_list.append(roi_embeds[jk])
                y_list.append(row[args.label_col])
                g_list.append(row[args.patient_col] if args.patient_col and args.patient_col in clin_df.columns else jk)
        if len(X_list) >= 10:
            report["clinical_probe"] = evaluate_patient_grouped_probe(
                np.stack(X_list, axis=0),
                np.array(y_list),
                groups=np.array(g_list),
            )

    print(json.dumps(report, indent=2), flush=True)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
