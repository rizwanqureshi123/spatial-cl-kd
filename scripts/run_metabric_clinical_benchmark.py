#!/usr/bin/env python3
"""METABRIC 611-Patient Spatial Proteomics Clinical Outcomes Benchmark.

Evaluates frozen single-cell spatial proteomics encoders (continual models + baselines) on 7 real,
outcomes-linked clinical endpoints across 611 METABRIC breast cancer patients (993,395 cells, 794 cores):
  1. 10-Year Overall Survival (OS; N=610, 296 events)  -> C-index (95% bootstrap CI), KM log-rank p,
                                                          univariable HR, and multivariable HR (+Age/Stage/Grade)
  2. Relapse-Free Survival (RFS; N=611, 246 events)    -> C-index (95% bootstrap CI), KM log-rank p, multivariable HR
  3. ER Status (N=611)                                 -> AUROC, AUPRC (95% patient bootstrap CI)
  4. PR Status (N=610; UNMEASURED in the 36-marker IMC panel!) -> AUROC, AUPRC (95% CI)
  5. HER2 Status (N=610)                               -> AUROC, AUPRC (95% CI)
  6. High Histologic Grade (Grade 3 vs 1-2; N=600)     -> AUROC, AUPRC (95% CI)
  7. PAM50 / Claudin-Low 6-Class Subtype (N=610)       -> Macro-AUROC (OvR), Macro-F1 (95% CI)

Includes TWO rigorous protocols:
  Protocol 1 (Full-Panel In-Distribution 5-Fold Patient-Grouped CV):
      Compares Clinical-Only (Age/Stage/Grade), Raw In-Panel Expression (mean+std+q75),
      Expert 32-Phenotype Proportions, and every frozen continual/oracle model (extracting
      [center_mean, center_std, niche_mean, niche_std] + optional Fusion with Raw).
  Protocol 2 (Cross-Hospital Mismatched-Panel Clinical Transfer):
      Trains patient clinical heads on Hospital A (full 36-marker panel) and tests ZERO-SHOT on
      Hospital B held-out patients whose antibody panel is missing key markers (e.g., dropping
      ER, HER2, panCK, Ki-67, CK5, CK8-18, CD3, CD8A, CD20, CD68, FOXP3, PD1 -> 33% panel shift).
      Directly tests whether panel-agnostic VMD + ESM-2 representations preserve clinical utility
      across heterogeneous hospital panels where raw feature tables break.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any
import warnings

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

warnings.filterwarnings("ignore")

from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

from spatial_kd.data.marker_vocab import MarkerVocabulary, canonicalize_marker
from spatial_kd.single_cell.model import SpatialCLKDModel

# Realistic mismatched hospital panel: 12 key tumor/immune markers ABSENT at Hospital B
DROPPED_PANEL_MARKERS = [
    "ER", "HER2", "PANCK", "KI67", "CK5", "KRT8_18",
    "CD3", "CD8A", "CD20", "CD68", "FOXP3", "PD1",
]


def load_spatial_model(ckpt_path: Path, device: torch.device) -> tuple[SpatialCLKDModel, dict[str, Any]]:
    """Auto-infer SpatialCLKDModel architecture hyperparameters from checkpoint state_dict."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    summ = raw.get("summary", {}) if isinstance(raw, dict) else {}

    d_model = int(sd["final_norm.weight"].shape[0])
    plm_dim = int(sd["plm_proj.0.weight"].shape[0])
    block_ids = sorted({int(k.split(".")[1]) for k in sd.keys() if k.startswith("blocks.")})
    depth = len(block_ids)
    num_heads = int(sd["blocks.0.attn.rel_bias_mlp.2.bias"].shape[0])
    low_rank = any("q_proj.down.weight" in k or "q_proj.u.weight" in k or "q_proj.0.weight" in k for k in sd.keys())
    if "low_rank_backbone" in summ:
        low_rank = bool(summ["low_rank_backbone"])
    student_t = int(sd["imputation_decoder.3.bias"].shape[0]) == 3

    model = SpatialCLKDModel(
        plm_dim=plm_dim,
        d_model=d_model,
        depth=depth,
        num_heads=num_heads,
        low_rank=low_rank,
        rank_ratio=0.5,
        student_t_head=student_t,
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"    [warn] {ckpt_path.name}: {len(missing)} missing keys (e.g. {missing[:3]})", flush=True)
    model.to(device).eval()
    return model, summ


@torch.no_grad()
def extract_patient_embeddings(
    model: SpatialCLKDModel,
    X_kept: np.ndarray,
    coords_kept: np.ndarray,
    anchor_knn: np.ndarray,
    anchor_patient_idx: np.ndarray,
    markers: list[str],
    vocab: MarkerVocabulary,
    n_patients: int,
    device: torch.device,
    keep_marker_idx: list[int] | None = None,
    batch_size: int = 512,
    max_anchors_per_patient: int = 400,
) -> np.ndarray:
    """Extract multi-scale patient embeddings [N_patients, 4 * d_model] (center mean/std + niche mean/std)."""
    if keep_marker_idx is None:
        keep_marker_idx = list(range(len(markers)))
    sub_markers = [markers[i] for i in keep_marker_idx]
    _, m_plm_np = vocab.encode_markers(sub_markers)
    m_plm = torch.from_numpy(m_plm_np).to(device)  # [M, 640]
    m_len = len(sub_markers)

    # Uniformly subsample up to max_anchors_per_patient anchors per patient deterministically for fast extraction
    rng = np.random.default_rng(42)
    sel_list = []
    for p in range(n_patients):
        p_idx = np.where(anchor_patient_idx == p)[0]
        if len(p_idx) > max_anchors_per_patient:
            chosen = rng.choice(p_idx, size=max_anchors_per_patient, replace=False)
            chosen.sort()
            sel_list.append(chosen)
        else:
            sel_list.append(p_idx)
    sel = np.concatenate(sel_list)

    n_sel = len(sel)
    d_model = model.d_model
    c_all = np.zeros((n_sel, d_model), dtype=np.float32)
    n_all = np.zeros((n_sel, d_model), dtype=np.float32)
    sel_pats = anchor_patient_idx[sel]

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for start in range(0, n_sel, batch_size):
        end = min(n_sel, start + batch_size)
        b_idx = sel[start:end]
        bsz = len(b_idx)
        knn_b = anchor_knn[b_idx]  # [B, K]

        expr_b = X_kept[knn_b][:, :, keep_marker_idx].astype(np.float32)  # [B, K, M_sub]
        pos_b = coords_kept[knn_b].astype(np.float32)  # [B, K, 2]
        rel_b = pos_b - pos_b[:, 0:1, :]
        rms = np.sqrt(np.mean(np.sum(rel_b ** 2, axis=-1), axis=-1, keepdims=True))[:, :, None] + 1e-4
        rel_b = np.clip(rel_b / rms, -5.0, 5.0).astype(np.float32)

        expr_t = torch.from_numpy(expr_b).to(device, non_blocking=True)
        rel_t = torch.from_numpy(rel_b).to(device, non_blocking=True)
        plm_t = m_plm.unsqueeze(0).expand(bsz, m_len, -1)
        mask_t = torch.ones((bsz, m_len), dtype=torch.bool, device=device)

        with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
            out = model(expr_t, rel_t, plm_t, mask_t)
        c_all[start:end] = out["center_embed"].float().cpu().numpy()
        n_all[start:end] = out["niche_embed"].float().cpu().numpy()

    # Aggregate to patient-level descriptors: [mean(center), std(center), mean(niche), std(niche)]
    feats = np.zeros((n_patients, 4 * d_model), dtype=np.float32)
    for p in range(n_patients):
        mp = sel_pats == p
        if mp.any():
            cp = c_all[mp]
            np_ = n_all[mp]
            feats[p, 0:d_model] = cp.mean(axis=0)
            feats[p, d_model : 2 * d_model] = cp.std(axis=0)
            feats[p, 2 * d_model : 3 * d_model] = np_.mean(axis=0)
            feats[p, 3 * d_model : 4 * d_model] = np_.std(axis=0)
    return feats


@torch.no_grad()
def virtual_panel_complete_patients(
    model: SpatialCLKDModel,
    X_kept: np.ndarray,
    coords_kept: np.ndarray,
    anchor_knn: np.ndarray,
    anchor_patient_idx: np.ndarray,
    markers: list[str],
    vocab: MarkerVocabulary,
    n_patients: int,
    keep_marker_idx: list[int],
    drop_marker_idx: list[int],
    device: torch.device,
    batch_size: int = 512,
    max_anchors_per_patient: int = 400,
) -> tuple[np.ndarray, dict[str, float]]:
    """Virtual Panel Completion: encode Hospital B's 24 measured markers, zero-shot impute the 12 missing markers
    at single-cell resolution via decode_query_markers, assemble a completed 36-marker panel, and compute
    patient-level [mean, std, q75] matching Hospital A's exact clinical feature schema!

    Also returns per-marker and mean Pearson r of the zero-shot imputed markers against ground truth.
    """
    sub_markers = [markers[i] for i in keep_marker_idx]
    drop_markers = [markers[i] for i in drop_marker_idx]
    _, m_plm_np = vocab.encode_markers(sub_markers)
    _, q_plm_np = vocab.encode_markers(drop_markers)
    m_plm = torch.from_numpy(m_plm_np).to(device)  # [M_keep, 640]
    q_plm = torch.from_numpy(q_plm_np).to(device)  # [M_drop, 640]
    m_len = len(sub_markers)

    rng = np.random.default_rng(42)
    sel_list = []
    for p in range(n_patients):
        p_idx = np.where(anchor_patient_idx == p)[0]
        if len(p_idx) > max_anchors_per_patient:
            chosen = rng.choice(p_idx, size=max_anchors_per_patient, replace=False)
            chosen.sort()
            sel_list.append(chosen)
        else:
            sel_list.append(p_idx)
    sel = np.concatenate(sel_list)
    n_sel = len(sel)
    sel_pats = anchor_patient_idx[sel]

    # Completed single-cell center expression matrix for sampled anchors [N_sel, M_full]
    center_ids = anchor_knn[sel, 0]
    X_true_sel = X_kept[center_ids].astype(np.float32)  # [N_sel, M_full]
    X_comp_sel = X_true_sel.copy()
    pred_drop_all = np.zeros((n_sel, len(drop_marker_idx)), dtype=np.float32)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for start in range(0, n_sel, batch_size):
        end = min(n_sel, start + batch_size)
        b_idx = sel[start:end]
        bsz = len(b_idx)
        knn_b = anchor_knn[b_idx]

        expr_b = X_kept[knn_b][:, :, keep_marker_idx].astype(np.float32)
        pos_b = coords_kept[knn_b].astype(np.float32)
        rel_b = pos_b - pos_b[:, 0:1, :]
        rms = np.sqrt(np.mean(np.sum(rel_b ** 2, axis=-1), axis=-1, keepdims=True))[:, :, None] + 1e-4
        rel_b = np.clip(rel_b / rms, -5.0, 5.0).astype(np.float32)

        expr_t = torch.from_numpy(expr_b).to(device, non_blocking=True)
        rel_t = torch.from_numpy(rel_b).to(device, non_blocking=True)
        plm_t = m_plm.unsqueeze(0).expand(bsz, m_len, -1)
        mask_t = torch.ones((bsz, m_len), dtype=torch.bool, device=device)

        with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
            out = model(expr_t, rel_t, plm_t, mask_t)
            dec = model.decode_query_markers(out["center_embed"], out["niche_embed"], q_plm)
            pred_q = dec[0] if isinstance(dec, tuple) else dec  # [B, M_drop]
        pred_drop_all[start:end] = pred_q.float().cpu().numpy()

    # Fill the 12 imputed markers into the completed 36-marker single-cell panel
    X_comp_sel[:, drop_marker_idx] = pred_drop_all

    # Compute zero-shot imputation Pearson r per dropped marker (ground-truth check)
    imp_stats: dict[str, float] = {}
    rs = []
    for j, midx in enumerate(drop_marker_idx):
        p_j = pred_drop_all[:, j]
        t_j = X_true_sel[:, midx]
        r_j = float(np.corrcoef(p_j, t_j)[0, 1]) if np.std(p_j) > 1e-8 and np.std(t_j) > 1e-8 else 0.0
        imp_stats[markers[midx]] = round(r_j, 4)
        rs.append(r_j)
    imp_stats["mean_dropped_r"] = round(float(np.mean(rs)), 4)

    # Aggregate completed 36-marker panel into [mean, std, q75] matching Hospital A's exact schema!
    m_full = len(markers)
    c_mean = np.zeros((n_patients, m_full), dtype=np.float32)
    c_std = np.zeros((n_patients, m_full), dtype=np.float32)
    c_q75 = np.zeros((n_patients, m_full), dtype=np.float32)
    for p in range(n_patients):
        mp = sel_pats == p
        if mp.any():
            xp = X_comp_sel[mp]
            c_mean[p] = xp.mean(axis=0)
            c_std[p] = xp.std(axis=0)
            c_q75[p] = np.percentile(xp, 75, axis=0)
    return np.concatenate([c_mean, c_std, c_q75], axis=1), imp_stats


def bootstrap_ci(y_true: np.ndarray, y_score: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    point = float(metric_fn(y_true, y_score))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            v = float(metric_fn(y_true[idx], y_score[idx]))
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if len(vals) < 50:
        return point, point, point
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def eval_binary_cv(
    X_tr_all: np.ndarray,
    y_all: np.ndarray,
    X_te_all: np.ndarray | None = None,
    pca_dim: int = 48,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Strict 5-fold patient-grouped CV for binary endpoints; supports cross-panel train(X_tr_all)->test(X_te_all)."""
    if X_te_all is None:
        X_te_all = X_tr_all
    valid = y_all >= 0
    Xtr = X_tr_all[valid]
    Xte = X_te_all[valid]
    y = y_all[valid].astype(np.int32)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_prob = np.zeros(len(y), dtype=np.float64)

    for tr_i, va_i in skf.split(Xtr, y):
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(Xtr[tr_i])
        x_va_s = scaler.transform(Xte[va_i])
        if x_tr_s.shape[1] > pca_dim:
            pca = PCA(n_components=min(pca_dim, len(tr_i) - 2, x_tr_s.shape[1]), random_state=42)
            x_tr_s = pca.fit_transform(x_tr_s)
            x_va_s = pca.transform(x_va_s)
        clf = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced")
        clf.fit(x_tr_s, y[tr_i])
        oof_prob[va_i] = clf.predict_proba(x_va_s)[:, 1]

    auroc, lo_r, hi_r = bootstrap_ci(y, oof_prob, roc_auc_score)
    auprc, lo_p, hi_p = bootstrap_ci(y, oof_prob, average_precision_score)
    return {
        "n": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(lo_r, 4), round(hi_r, 4)],
        "auprc": round(auprc, 4),
        "auprc_ci95": [round(lo_p, 4), round(hi_p, 4)],
    }


def eval_multiclass_cv(
    X_tr_all: np.ndarray,
    labels_str: pd.Series,
    X_te_all: np.ndarray | None = None,
    pca_dim: int = 48,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Strict 5-fold patient-grouped CV for PAM50 / Claudin-low multiclass molecular subtype."""
    if X_te_all is None:
        X_te_all = X_tr_all
    s = labels_str.fillna("").astype(str)
    vc = s.value_counts()
    keep_classes = sorted([k for k, v in vc.items() if k != "" and k != "NC" and v >= 10])
    valid = s.isin(keep_classes).to_numpy()
    cls_to_i = {c: i for i, c in enumerate(keep_classes)}
    y = s[valid].map(cls_to_i).to_numpy(dtype=np.int32)
    Xtr = X_tr_all[valid]
    Xte = X_te_all[valid]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_prob = np.zeros((len(y), len(keep_classes)), dtype=np.float64)

    for tr_i, va_i in skf.split(Xtr, y):
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(Xtr[tr_i])
        x_va_s = scaler.transform(Xte[va_i])
        if x_tr_s.shape[1] > pca_dim:
            pca = PCA(n_components=min(pca_dim, len(tr_i) - 2, x_tr_s.shape[1]), random_state=42)
            x_tr_s = pca.fit_transform(x_tr_s)
            x_va_s = pca.transform(x_va_s)
        clf = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced")
        clf.fit(x_tr_s, y[tr_i])
        oof_prob[va_i] = clf.predict_proba(x_va_s)

    pred = oof_prob.argmax(axis=1)
    auroc, lo_r, hi_r = bootstrap_ci(
        y, oof_prob, lambda yt, yp: roc_auc_score(yt, yp, multi_class="ovr", average="macro")
    )
    mf1, lo_f, hi_f = bootstrap_ci(
        y, pred, lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)
    )
    return {
        "n": int(len(y)),
        "classes": keep_classes,
        "macro_auroc": round(auroc, 4),
        "macro_auroc_ci95": [round(lo_r, 4), round(hi_r, 4)],
        "macro_f1": round(mf1, 4),
        "macro_f1_ci95": [round(lo_f, 4), round(hi_f, 4)],
    }


def eval_survival_cv(
    X_tr_all: np.ndarray,
    time_all: np.ndarray,
    event_all: np.ndarray,
    clin_df: pd.DataFrame,
    X_te_all: np.ndarray | None = None,
    pca_dim: int = 24,
    penalizer: float = 1.0,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Strict 5-fold patient-grouped CoxPH survival CV + KM log-rank + multivariable Cox adjustment."""
    if X_te_all is None:
        X_te_all = X_tr_all
    valid = (event_all >= 0) & np.isfinite(time_all) & (time_all > 0)
    Xtr = X_tr_all[valid]
    Xte = X_te_all[valid]
    t = time_all[valid].astype(np.float64)
    e = event_all[valid].astype(np.int32)
    cdf = clin_df.loc[valid].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_risk = np.zeros(len(t), dtype=np.float64)

    for tr_i, va_i in skf.split(Xtr, e):
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(Xtr[tr_i])
        x_va_s = scaler.transform(Xte[va_i])
        if x_tr_s.shape[1] > pca_dim:
            pca = PCA(n_components=min(pca_dim, len(tr_i) - 5, x_tr_s.shape[1]), random_state=42)
            x_tr_s = pca.fit_transform(x_tr_s)
            x_va_s = pca.transform(x_va_s)

        cols = [f"f{j}" for j in range(x_tr_s.shape[1])]
        df_tr = pd.DataFrame(x_tr_s, columns=cols)
        df_tr["T"] = t[tr_i]
        df_tr["E"] = e[tr_i]
        df_va = pd.DataFrame(x_va_s, columns=cols)

        cph = CoxPHFitter(penalizer=penalizer)
        cph.fit(df_tr, duration_col="T", event_col="E")
        oof_risk[va_i] = cph.predict_log_partial_hazard(df_va).to_numpy(dtype=np.float64)

    # Harrell C-index (higher risk -> shorter survival, so pass -oof_risk)
    def _cidx(idx_arr):
        return float(concordance_index(t[idx_arr], -oof_risk[idx_arr], e[idx_arr]))

    all_i = np.arange(len(t))
    c_point = _cidx(all_i)
    rng = np.random.default_rng(42)
    c_boots = []
    for _ in range(1000):
        bi = rng.integers(0, len(t), size=len(t))
        try:
            c_boots.append(_cidx(bi))
        except Exception:
            continue
    c_lo, c_hi = float(np.percentile(c_boots, 2.5)), float(np.percentile(c_boots, 97.5))

    # Median-split out-of-fold Kaplan-Meier log-rank test
    med = float(np.median(oof_risk))
    hi_m = oof_risk >= med
    lo_m = ~hi_m
    lr_res = logrank_test(t[hi_m], t[lo_m], event_observed_A=e[hi_m], event_observed_B=e[lo_m])

    # Univariable & Multivariable CoxPH (adjusting for Age, Stage, Grade)
    z_risk = (oof_risk - oof_risk.mean()) / (oof_risk.std() + 1e-8)
    uni_df = pd.DataFrame({"T": t, "E": e, "spatial_risk_z": z_risk})
    cph_u = CoxPHFitter(penalizer=0.01).fit(uni_df, duration_col="T", event_col="E")
    uni_hr = float(np.exp(cph_u.params_["spatial_risk_z"]))
    uni_p = float(cph_u.summary.loc["spatial_risk_z", "p"])

    mv_df = pd.DataFrame(
        {
            "T": t,
            "E": e,
            "spatial_risk_z": z_risk,
            "age_z": (cdf["age_dx"].fillna(cdf["age_dx"].median()) - cdf["age_dx"].median()) / (cdf["age_dx"].std() + 1e-8),
            "stage": cdf["stage_num"].fillna(cdf["stage_num"].median()),
            "grade": cdf["grade_num"].fillna(cdf["grade_num"].median()),
        }
    )
    cph_mv = CoxPHFitter(penalizer=0.01).fit(mv_df, duration_col="T", event_col="E")
    mv_hr = float(np.exp(cph_mv.params_["spatial_risk_z"]))
    mv_p = float(cph_mv.summary.loc["spatial_risk_z", "p"])
    mv_cidx = float(cph_mv.concordance_index_)

    return {
        "n": int(len(t)),
        "events": int(e.sum()),
        "c_index": round(c_point, 4),
        "c_index_ci95": [round(c_lo, 4), round(c_hi, 4)],
        "km_logrank_p": float(lr_res.p_value),
        "uni_hr_per_sd": round(uni_hr, 4),
        "uni_p": float(uni_p),
        "multivar_hr_per_sd": round(mv_hr, 4),
        "multivar_p": float(mv_p),
        "multivar_c_index": round(mv_cidx, 4),
    }


def eval_feature_set(
    name: str,
    X_tr: np.ndarray,
    clin: pd.DataFrame,
    X_te: np.ndarray | None = None,
) -> dict[str, Any]:
    res = {
        "feature_dim": int(X_tr.shape[1]),
        "OS_10yr": eval_survival_cv(X_tr, clin["os_months"].to_numpy(), clin["os_event"].to_numpy(), clin, X_te_all=X_te),
        "RFS": eval_survival_cv(X_tr, clin["rfs_months"].to_numpy(), clin["rfs_event"].to_numpy(), clin, X_te_all=X_te),
        "ER_status": eval_binary_cv(X_tr, clin["er_pos"].to_numpy(), X_te_all=X_te),
        "PR_status_unmeasured": eval_binary_cv(X_tr, clin["pr_pos"].to_numpy(), X_te_all=X_te),
        "HER2_status": eval_binary_cv(X_tr, clin["her2_pos"].to_numpy(), X_te_all=X_te),
        "Grade_3_vs_12": eval_binary_cv(X_tr, clin["grade_high"].to_numpy(), X_te_all=X_te),
        "PAM50_6class": eval_multiclass_cv(X_tr, clin["CLAUDIN_SUBTYPE"], X_te_all=X_te),
    }
    print(
        f"  [{name:34s}] OS C={res['OS_10yr']['c_index']:.3f} (mvHR={res['OS_10yr']['multivar_hr_per_sd']:.2f}, p={res['OS_10yr']['multivar_p']:.1e}) | "
        f"RFS C={res['RFS']['c_index']:.3f} | ER={res['ER_status']['auroc']:.3f} | "
        f"PR(unm)={res['PR_status_unmeasured']['auroc']:.3f} | HER2={res['HER2_status']['auroc']:.3f} | "
        f"Grade={res['Grade_3_vs_12']['auroc']:.3f} | PAM50={res['PAM50_6class']['macro_auroc']:.3f}",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="METABRIC 611-Patient Clinical Outcomes Benchmark")
    parser.add_argument(
        "--prepared-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/clinical_imc/metabric_prepared",
    )
    parser.add_argument(
        "--esm2-path",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d.npz",
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="*",
        default=[],
        help="List of name=path pairs to SpatialCLKDModel checkpoints.",
    )
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--max-anchors-per-patient", type=int, default=400)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    t0 = time.perf_counter()
    pdir = Path(args.prepared_dir)
    clin = pd.read_csv(pdir / "metabric_clinical_patients.csv")
    z = np.load(pdir / "metabric_clinical_niches.npz", allow_pickle=False)

    X_kept = z["X"]
    coords_kept = z["coords"]
    anchor_knn = z["anchor_knn"]
    anchor_patient_idx = z["anchor_patient_idx"]
    markers = [str(m) for m in z["markers"].tolist()]
    n_pat = len(clin)

    raw_mean = z["pat_raw_mean"]
    raw_std = z["pat_raw_std"]
    raw_q75 = z["pat_raw_q75"]
    pheno_frac = z["pat_pheno_frac"]

    # Build marker indices for Protocol 2 (Hospital B missing 12 key markers = 33% panel drop)
    drop_set = {canonicalize_marker(m) for m in DROPPED_PANEL_MARKERS}
    keep_idx = [i for i, m in enumerate(markers) if canonicalize_marker(m) not in drop_set]
    dropped_actual = [m for i, m in enumerate(markers) if i not in keep_idx]
    print(f"Loaded METABRIC clinical benchmark: {n_pat} patients, {len(markers)} markers.", flush=True)
    print(f"Protocol 2 Cross-Panel Drop ({len(dropped_actual)}/{len(markers)} dropped): {dropped_actual}", flush=True)

    # Clinical-only baseline (Age, Stage, Grade)
    clin_only = np.column_stack(
        [
            clin["age_dx"].fillna(clin["age_dx"].median()).to_numpy(dtype=np.float32),
            clin["stage_num"].fillna(clin["stage_num"].median()).to_numpy(dtype=np.float32),
            clin["grade_num"].fillna(clin["grade_num"].median()).to_numpy(dtype=np.float32),
        ]
    )
    raw_full = np.concatenate([raw_mean, raw_std, raw_q75], axis=1)
    # For Raw expression under Protocol 2 (missing 12 markers at Hospital B): zero-fill missing channels
    raw_mean_drop = raw_mean.copy()
    raw_std_drop = raw_std.copy()
    raw_q75_drop = raw_q75.copy()
    drop_cols = [i for i in range(len(markers)) if i not in keep_idx]
    raw_mean_drop[:, drop_cols] = 0.0
    raw_std_drop[:, drop_cols] = 0.0
    raw_q75_drop[:, drop_cols] = 0.0
    raw_shifted = np.concatenate([raw_mean_drop, raw_std_drop, raw_q75_drop], axis=1)

    results: dict[str, Any] = {
        "cohort": "Danenberg_2022_METABRIC_Breast_IMC",
        "n_patients": n_pat,
        "n_markers_full": len(markers),
        "n_markers_shifted": len(keep_idx),
        "dropped_markers": dropped_actual,
        "protocol1_full_panel": {},
        "protocol2_cross_panel_shift": {},
        "protocol2b_virtual_panel_completion": {},
        "protocol2b_imputation_r": {},
    }

    print("\n=== PROTOCOL 1: Full-Panel 5-Fold Patient-Grouped CV (611 Patients) ===", flush=True)
    results["protocol1_full_panel"]["Clinical_Only_AgeStageGrade"] = eval_feature_set(
        "Clinical_Only (Age+Stage+Grade)", clin_only, clin
    )
    results["protocol1_full_panel"]["Raw_InPanel_MeanStdQ75"] = eval_feature_set(
        "Raw In-Panel (Mean+Std+Q75)", raw_full, clin
    )
    results["protocol1_full_panel"]["Expert_32Phenotype_Proportions"] = eval_feature_set(
        "Expert 32-Phenotype Fractions", pheno_frac, clin
    )

    print("\n=== PROTOCOL 2: Cross-Hospital Panel Shift (Train 36ch -> Test 24ch Zero-Shot) ===", flush=True)
    results["protocol2_cross_panel_shift"]["Raw_InPanel_ZeroFilled"] = eval_feature_set(
        "Raw In-Panel (Zero-Fill Missing)", raw_full, clin, X_te=raw_shifted
    )

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = MarkerVocabulary(plm_dim=640)
    vocab.load_esm2_npz(args.esm2_path)

    for spec in args.checkpoints:
        if "=" not in spec:
            continue
        name, p_str = spec.split("=", 1)
        ckpt_p = Path(p_str)
        if not ckpt_p.exists():
            print(f"  [SKIP] {name}: checkpoint not found at {ckpt_p}", flush=True)
            continue
        print(f"\n--- Evaluating checkpoint: {name} ({ckpt_p.name}) on {device} ---", flush=True)
        model, _ = load_spatial_model(ckpt_p, device=device)

        emb_full = extract_patient_embeddings(
            model, X_kept, coords_kept, anchor_knn, anchor_patient_idx,
            markers, vocab, n_pat, device=device, keep_marker_idx=None,
            max_anchors_per_patient=args.max_anchors_per_patient,
        )
        emb_shift = extract_patient_embeddings(
            model, X_kept, coords_kept, anchor_knn, anchor_patient_idx,
            markers, vocab, n_pat, device=device, keep_marker_idx=keep_idx,
            max_anchors_per_patient=args.max_anchors_per_patient,
        )
        vpc_panel, imp_stats = virtual_panel_complete_patients(
            model, X_kept, coords_kept, anchor_knn, anchor_patient_idx,
            markers, vocab, n_pat, keep_marker_idx=keep_idx, drop_marker_idx=drop_cols,
            device=device, max_anchors_per_patient=args.max_anchors_per_patient,
        )
        print(f"    Virtual Panel Completion (12 dropped markers) mean r = {imp_stats['mean_dropped_r']:.4f} | {imp_stats}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        results["protocol1_full_panel"][name] = eval_feature_set(f"{name} (Full 36ch)", emb_full, clin)
        results["protocol1_full_panel"][f"{name}+Raw"] = eval_feature_set(
            f"{name} + Raw Fusion", np.concatenate([emb_full, raw_full], axis=1), clin
        )
        results["protocol2_cross_panel_shift"][name] = eval_feature_set(
            f"{name} (36ch->24ch Emb)", emb_full, clin, X_te=emb_shift
        )
        results["protocol2b_virtual_panel_completion"][name] = eval_feature_set(
            f"{name} (36ch->24ch VPC)", raw_full, clin, X_te=vpc_panel
        )
        results["protocol2b_imputation_r"][name] = imp_stats

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL METABRIC CLINICAL BENCHMARKS COMPLETE in {results['elapsed_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
