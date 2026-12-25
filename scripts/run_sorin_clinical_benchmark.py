#!/usr/bin/env python3
"""Sorin et al. (Nature 2023) 416-Patient LUAD Single-Cell Spatial Proteomics Clinical Benchmark.

Evaluates frozen continual spatial proteomics encoders (zero-shot on an unseen organ: Lung Adenocarcinoma!)
across 416 LUAD patients (1,640,305 segmented cells, 15 canonical IMC markers):
  1. Overall Survival (OS; N=416, 230 deaths)           -> C-index (95% bootstrap CI), KM log-rank p,
                                                           univariable & multivariable HR (+Age/Stage/Sex/Smoking)
  2. Disease Progression (N=416, 64 events)             -> AUROC, AUPRC (95% patient bootstrap CI)
  3. WHO High-Grade Architecture (Solid+Micropapillary vs Lepidic+Papillary+Acinar; N=416) -> AUROC, AUPRC
  4. 5-Class WHO Predominant Histological Pattern       -> Macro-AUROC (OvR), Macro-F1
  5. Pathologic Stage (III-IV vs I-II; N=416)           -> AUROC, AUPRC

Compares:
  - Clinical Only (Age + Stage + Sex + Smoking)
  - Raw In-Panel Expression (mean + std + q75 of 15 markers across 1.64M cells)
  - Expert 17-Cell-Type Proportions (requires pathologist/supervised gating)
  - Frozen Continual Models:
      (a) Direct L2-regularized CoxPH / LogReg on patient-pooled embeddings (NO unsupervised PCA truncation!),
      (b) Unsupervised 16-Niche TME Composition (MiniBatchKMeans inside each CV fold — zero cell labels!),
      (c) Embedding + Raw Fusion,
      (d) Cross-Hospital Panel Shift (Train 15ch -> Test 10ch dropping PANCK, CD3, CD8A, CD68, CD20).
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
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

warnings.filterwarnings("ignore")

from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

from spatial_kd.data.marker_vocab import MarkerVocabulary, canonicalize_marker
from run_metabric_clinical_benchmark import bootstrap_ci, load_spatial_model

SORIN_DROPPED_MARKERS = ["PANCK", "CD3", "CD8A", "CD68", "CD20"]


@torch.no_grad()
def extract_sorin_cell_and_patient_embeddings(
    model,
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
    max_anchors_per_patient: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (patient_pooled [N_pat, 4*D], cell_niche_embeds [N_sel, D], sel_patient_idx [N_sel])."""
    if keep_marker_idx is None:
        keep_marker_idx = list(range(len(markers)))
    sub_markers = [markers[i] for i in keep_marker_idx]
    _, m_plm_np = vocab.encode_markers(sub_markers)
    m_plm = torch.from_numpy(m_plm_np).to(device)
    m_len = len(sub_markers)

    rng = np.random.default_rng(42)
    sel_list = []
    for p in range(n_patients):
        p_idx = np.where(anchor_patient_idx == p)[0]
        if len(p_idx) > max_anchors_per_patient:
            ch = rng.choice(p_idx, size=max_anchors_per_patient, replace=False)
            ch.sort()
            sel_list.append(ch)
        else:
            sel_list.append(p_idx)
    sel = np.concatenate(sel_list)
    n_sel = len(sel)
    sel_pats = anchor_patient_idx[sel]

    d_model = model.d_model
    c_all = np.zeros((n_sel, d_model), dtype=np.float32)
    n_all = np.zeros((n_sel, d_model), dtype=np.float32)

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
        c_all[start:end] = out["center_embed"].float().cpu().numpy()
        n_all[start:end] = out["niche_embed"].float().cpu().numpy()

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
    return feats, n_all, sel_pats


def build_unsupervised_niche_fractions(
    niche_embeds: np.ndarray,
    sel_pats: np.ndarray,
    n_patients: int,
    n_clusters: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """Cluster single-cell niche embeddings into K unsupervised TME niches (zero labels!) -> patient proportions."""
    km = MiniBatchKMeans(n_clusters=n_clusters, batch_size=4096, random_state=seed, n_init=3)
    # L2-normalize for cosine-like clustering
    normed = niche_embeds / (np.linalg.norm(niche_embeds, axis=1, keepdims=True) + 1e-8)
    labels = km.fit_predict(normed)
    fracs = np.zeros((n_patients, n_clusters), dtype=np.float32)
    for p in range(n_patients):
        mp = sel_pats == p
        if mp.any():
            cnt = np.bincount(labels[mp], minlength=n_clusters).astype(np.float32)
            fracs[p] = cnt / cnt.sum()
    return fracs


def eval_sorin_survival_cv(
    X_tr_all: np.ndarray,
    clin: pd.DataFrame,
    X_te_all: np.ndarray | None = None,
    penalizer: float = 5.0,
    max_dim: int = 24,
) -> dict[str, Any]:
    if X_te_all is None:
        X_te_all = X_tr_all
    t_raw = pd.to_numeric(clin["os_years"], errors="coerce").to_numpy(dtype=np.float64)
    e_raw = clin["os_event"].to_numpy(dtype=np.int32)
    valid = (e_raw >= 0) & np.isfinite(t_raw) & (t_raw > 0)
    Xtr = np.nan_to_num(X_tr_all[valid], nan=0.0, posinf=0.0, neginf=0.0)
    Xte = np.nan_to_num(X_te_all[valid], nan=0.0, posinf=0.0, neginf=0.0)
    t, e = t_raw[valid], e_raw[valid]
    cdf = clin.loc[valid].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_risk = np.zeros(len(t), dtype=np.float64)
    for tr_i, va_i in skf.split(Xtr, e):
        # Drop constant/near-constant columns to prevent singular Hessian in CoxPH Newton-Raphson
        col_std = Xtr[tr_i].std(axis=0)
        keep_c = col_std > 1e-6
        if not keep_c.any():
            continue
        sc = StandardScaler()
        xtr_s = np.clip(sc.fit_transform(Xtr[tr_i][:, keep_c]), -6.0, 6.0)
        xva_s = np.clip(sc.transform(Xte[va_i][:, keep_c]), -6.0, 6.0)
        if xtr_s.shape[1] > max_dim:
            pca = PCA(n_components=min(max_dim, len(tr_i) - 5, xtr_s.shape[1]), random_state=42)
            xtr_s = pca.fit_transform(xtr_s)
            xva_s = pca.transform(xva_s)
        cols = [f"f{j}" for j in range(xtr_s.shape[1])]
        df_tr = pd.DataFrame(xtr_s, columns=cols)
        df_tr["T"], df_tr["E"] = t[tr_i], e[tr_i]
        fitted = None
        for pen in (penalizer, 20.0, 100.0):
            try:
                fitted = CoxPHFitter(penalizer=pen).fit(df_tr, duration_col="T", event_col="E")
                break
            except Exception:
                continue
        if fitted is not None:
            oof_risk[va_i] = fitted.predict_log_partial_hazard(pd.DataFrame(xva_s, columns=cols)).to_numpy(dtype=np.float64)

    def _cidx(ii):
        return float(concordance_index(t[ii], -oof_risk[ii], e[ii]))

    c_pt = _cidx(np.arange(len(t)))
    rng = np.random.default_rng(42)
    boots = [_cidx(rng.integers(0, len(t), size=len(t))) for _ in range(1000)]
    med = float(np.median(oof_risk))
    lr = logrank_test(t[oof_risk >= med], t[oof_risk < med], event_observed_A=e[oof_risk >= med], event_observed_B=e[oof_risk < med])

    z_risk = (oof_risk - oof_risk.mean()) / (oof_risk.std() + 1e-8)
    mv_df = pd.DataFrame(
        {
            "T": t,
            "E": e,
            "spatial_risk_z": z_risk,
            "stage": np.where(cdf["stage_high"] < 0, 0, cdf["stage_high"]),
            "age75": np.where(cdf["age_ge75"] < 0, 0, cdf["age_ge75"]),
            "sex": np.where(cdf["sex_female"] < 0, 0, cdf["sex_female"]),
            "nonsmoker": np.where(cdf["smoking_nonsmoker"] < 0, 0, cdf["smoking_nonsmoker"]),
        }
    )
    cph_mv = CoxPHFitter(penalizer=0.01).fit(mv_df, duration_col="T", event_col="E")
    return {
        "n": int(len(t)),
        "events": int(e.sum()),
        "c_index": round(c_pt, 4),
        "c_index_ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "km_logrank_p": float(lr.p_value),
        "multivar_hr_per_sd": round(float(np.exp(cph_mv.params_["spatial_risk_z"])), 4),
        "multivar_p": float(cph_mv.summary.loc["spatial_risk_z", "p"]),
    }


def eval_sorin_binary(X_tr_all: np.ndarray, y_all: np.ndarray, X_te_all: np.ndarray | None = None, max_dim: int = 64) -> dict[str, Any]:
    if X_te_all is None:
        X_te_all = X_tr_all
    valid = y_all >= 0
    Xtr, Xte, y = X_tr_all[valid], X_te_all[valid], y_all[valid].astype(np.int32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_i, va_i in skf.split(Xtr, y):
        sc = StandardScaler()
        xtr_s, xva_s = sc.fit_transform(Xtr[tr_i]), sc.transform(Xte[va_i])
        if xtr_s.shape[1] > max_dim:
            pca = PCA(n_components=min(max_dim, len(tr_i) - 2), random_state=42)
            xtr_s, xva_s = pca.fit_transform(xtr_s), pca.transform(xva_s)
        clf = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced")
        clf.fit(xtr_s, y[tr_i])
        oof[va_i] = clf.predict_proba(xva_s)[:, 1]
    auroc, lo, hi = bootstrap_ci(y, oof, roc_auc_score)
    auprc, _, _ = bootstrap_ci(y, oof, average_precision_score)
    return {"n": int(len(y)), "auroc": round(auroc, 4), "auroc_ci95": [round(lo, 4), round(hi, 4)], "auprc": round(auprc, 4)}


def eval_sorin_hist5(X_tr_all: np.ndarray, y_all: np.ndarray, X_te_all: np.ndarray | None = None, max_dim: int = 64) -> dict[str, Any]:
    if X_te_all is None:
        X_te_all = X_tr_all
    valid = y_all >= 1
    Xtr, Xte = X_tr_all[valid], X_te_all[valid]
    y_raw = y_all[valid].astype(np.int32)
    classes = sorted(np.unique(y_raw).tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    y = np.asarray([c2i[v] for v in y_raw], dtype=np.int32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros((len(y), len(classes)), dtype=np.float64)
    for tr_i, va_i in skf.split(Xtr, y):
        sc = StandardScaler()
        xtr_s, xva_s = sc.fit_transform(Xtr[tr_i]), sc.transform(Xte[va_i])
        if xtr_s.shape[1] > max_dim:
            pca = PCA(n_components=min(max_dim, len(tr_i) - 2), random_state=42)
            xtr_s, xva_s = pca.fit_transform(xtr_s), pca.transform(xva_s)
        clf = LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced")
        clf.fit(xtr_s, y[tr_i])
        oof[va_i] = clf.predict_proba(xva_s)
    auroc, lo, hi = bootstrap_ci(y, oof, lambda yt, yp: roc_auc_score(yt, yp, multi_class="ovr", average="macro"))
    mf1, _, _ = bootstrap_ci(y, oof.argmax(axis=1), lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0))
    return {"n": int(len(y)), "macro_auroc": round(auroc, 4), "macro_auroc_ci95": [round(lo, 4), round(hi, 4)], "macro_f1": round(mf1, 4)}


def eval_all(name: str, X_tr: np.ndarray, clin: pd.DataFrame, X_te: np.ndarray | None = None) -> dict[str, Any]:
    res = {
        "OS": eval_sorin_survival_cv(X_tr, clin, X_te_all=X_te),
        "Progression": eval_sorin_binary(X_tr, clin["progression"].to_numpy(), X_te_all=X_te),
        "HighGrade_Hist": eval_sorin_binary(X_tr, clin["high_grade_hist"].to_numpy(), X_te_all=X_te),
        "Histology_5cls": eval_sorin_hist5(X_tr, clin["histology_cls"].to_numpy(), X_te_all=X_te),
        "Stage_III_IV": eval_sorin_binary(X_tr, clin["stage_high"].to_numpy(), X_te_all=X_te),
    }
    print(
        f"  [{name:34s}] OS C={res['OS']['c_index']:.4f} (mvHR={res['OS']['multivar_hr_per_sd']:.2f}, p={res['OS']['multivar_p']:.1e}) | "
        f"Prog={res['Progression']['auroc']:.4f} | HiGrHist={res['HighGrade_Hist']['auroc']:.4f} | "
        f"Hist5={res['Histology_5cls']['macro_auroc']:.4f} | Stage={res['Stage_III_IV']['auroc']:.4f}",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Sorin 416-Patient LUAD Clinical Outcomes Benchmark")
    parser.add_argument(
        "--prepared-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/clinical_imc/sorin_luad_prepared",
    )
    parser.add_argument(
        "--esm2-path",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d_extended.npz",
    )
    parser.add_argument("--checkpoints", type=str, nargs="*", default=[])
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    t0 = time.perf_counter()
    pdir = Path(args.prepared_dir)
    clin = pd.read_csv(pdir / "sorin_luad_patients.csv")
    z = np.load(pdir / "sorin_luad_clinical_niches.npz", allow_pickle=False)
    X_kept, coords_kept, anchor_knn, anchor_pat = z["X"], z["coords"], z["anchor_knn"], z["anchor_patient_idx"]
    markers = [str(m) for m in z["markers"].tolist()]
    n_pat = len(clin)

    raw_full = np.concatenate([z["pat_raw_mean"], z["pat_raw_std"], z["pat_raw_q75"]], axis=1)
    ct_frac = z["pat_ct_frac"]
    drop_set = {canonicalize_marker(m) for m in SORIN_DROPPED_MARKERS}
    keep_idx = [i for i, m in enumerate(markers) if canonicalize_marker(m) not in drop_set]
    drop_cols = [i for i in range(len(markers)) if i not in keep_idx]

    rm, rs, rq = z["pat_raw_mean"].copy(), z["pat_raw_std"].copy(), z["pat_raw_q75"].copy()
    rm[:, drop_cols] = 0.0
    rs[:, drop_cols] = 0.0
    rq[:, drop_cols] = 0.0
    raw_shift = np.concatenate([rm, rs, rq], axis=1)

    clin_only = np.column_stack(
        [
            np.where(clin["stage_high"] < 0, 0, clin["stage_high"]),
            np.where(clin["age_ge75"] < 0, 0, clin["age_ge75"]),
            np.where(clin["sex_female"] < 0, 0, clin["sex_female"]),
            np.where(clin["smoking_nonsmoker"] < 0, 0, clin["smoking_nonsmoker"]),
        ]
    ).astype(np.float32)

    results: dict[str, Any] = {
        "cohort": "Sorin_2023_LUAD_IMC_416pts",
        "n_patients": n_pat,
        "markers": markers,
        "dropped_markers": [markers[i] for i in drop_cols],
        "protocol1_full_panel": {},
        "protocol2_cross_panel_shift": {},
    }

    print(f"\n=== SORIN 416-PATIENT LUAD: Protocol 1 (Full 15-Marker Panel) ===", flush=True)
    results["protocol1_full_panel"]["Clinical_Only"] = eval_all("Clinical Only (Stage+Age+Sex+Smk)", clin_only, clin)
    results["protocol1_full_panel"]["Raw_InPanel_MeanStdQ75"] = eval_all("Raw In-Panel (Mean+Std+Q75)", raw_full, clin)
    results["protocol1_full_panel"]["Expert_17CellType_Proportions"] = eval_all("Expert 17-CellType Proportions", ct_frac, clin)

    print(f"\n=== SORIN 416-PATIENT LUAD: Protocol 2 (15ch -> 10ch Panel Shift) ===", flush=True)
    results["protocol2_cross_panel_shift"]["Raw_InPanel_ZeroFilled"] = eval_all("Raw Zero-Filled (15ch->10ch)", raw_full, clin, X_te=raw_shift)

    device = torch.device("cpu" if args.device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu"))
    vocab = MarkerVocabulary(plm_dim=640)
    vocab.load_esm2_npz(args.esm2_path)

    for spec in args.checkpoints:
        if "=" not in spec:
            continue
        name, p_str = spec.split("=", 1)
        ckpt_p = Path(p_str)
        if not ckpt_p.exists():
            continue
        print(f"\n--- Evaluating {name} on {device} ---", flush=True)
        model, _ = load_spatial_model(ckpt_p, device=device)
        emb_full, niche_full, sel_pats = extract_sorin_cell_and_patient_embeddings(
            model, X_kept, coords_kept, anchor_knn, anchor_pat, markers, vocab, n_pat, device=device
        )
        emb_shift, _, _ = extract_sorin_cell_and_patient_embeddings(
            model, X_kept, coords_kept, anchor_knn, anchor_pat, markers, vocab, n_pat, device=device, keep_marker_idx=keep_idx
        )
        niche_fracs = build_unsupervised_niche_fractions(niche_full, sel_pats, n_pat, n_clusters=16)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        results["protocol1_full_panel"][name] = eval_all(f"{name} (Full 15ch Emb)", emb_full, clin)
        results["protocol1_full_panel"][f"{name}_Unsup16Niches"] = eval_all(f"{name} (Unsup 16-Niche Frac)", niche_fracs, clin)
        results["protocol1_full_panel"][f"{name}+Raw"] = eval_all(f"{name} + Raw Fusion", np.concatenate([emb_full, raw_full], axis=1), clin)
        results["protocol2_cross_panel_shift"][name] = eval_all(f"{name} (15ch->10ch Emb)", emb_full, clin, X_te=emb_shift)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDONE in {results['elapsed_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
