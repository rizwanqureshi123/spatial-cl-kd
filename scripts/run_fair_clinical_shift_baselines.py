#!/usr/bin/env python3
"""Fair Cross-Hospital Panel-Drop Clinical Baselines + Benjamini-Hochberg FDR Correction (CPU-Only).

Zero GPU usage. Runs in ~30-45s on CPU using the exact same prepared METABRIC (N=611) and
Sorin LUAD (N=416) clinical shards and exact 5-fold patient-grouped CV splits as the main clinical benchmarks.

Adds two fair panel-drop baselines alongside Zero-Filled Raw:
  1. Intersection-Trained Raw (24ch METABRIC / 10ch Sorin):
       Re-trains the clinical head strictly on the shared intersection markers (represents the
       upper bound when Hospital A knows Hospital B's panel in advance and re-trains a bespoke head).
  2. Ridge Impute-Then-Predict Raw (Zero-Leakage Out-of-Fold Cross-Marker Imputation):
       Inside each patient CV fold, fits an L2-regularized Ridge regressor strictly on the training
       patients (observed 24ch/10ch patient stats -> dropped 12ch/5ch patient stats), imputes the
       missing channels for held-out test patients, and applies Hospital A's full-panel head.

Also computes exact Benjamini-Hochberg FDR q-values across all evaluated checkpoints in
metabric_vpc_clinical.json and sorin_luad_clinical.json.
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

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from spatial_kd.data.marker_vocab import canonicalize_marker
from run_metabric_clinical_benchmark import DROPPED_PANEL_MARKERS, eval_feature_set
from run_sorin_clinical_benchmark import SORIN_DROPPED_MARKERS, eval_all as eval_sorin_all


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Exact Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(arr)
    ranked = arr[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = min(prev, ranked[i] * m / rank)
        q[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return [float(x) for x in out]


def build_oof_ridge_imputed_raw(
    raw_mean: np.ndarray,
    raw_std: np.ndarray,
    raw_q75: np.ndarray,
    keep_idx: list[int],
    drop_idx: list[int],
    strat_y: np.ndarray,
    alpha: float = 10.0,
) -> tuple[np.ndarray, float]:
    """Build strictly leak-free out-of-fold Ridge-imputed full raw feature matrix for Hospital B test folds.

    Returns (X_te_imputed [N, 3*M], mean_imputed_r_on_dropped_mean_channels).
    """
    n_pat, n_m = raw_mean.shape
    raw_full = np.concatenate([raw_mean, raw_std, raw_q75], axis=1).astype(np.float32)

    keep_cols = keep_idx + [i + n_m for i in keep_idx] + [i + 2 * n_m for i in keep_idx]
    drop_cols = drop_idx + [i + n_m for i in drop_idx] + [i + 2 * n_m for i in drop_idx]

    X_imp = raw_full.copy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_bin = np.where(np.isfinite(strat_y) & (strat_y > 0), 1, 0)

    for tr_i, te_i in skf.split(raw_full, y_bin):
        sc = StandardScaler()
        xtr = sc.fit_transform(raw_full[tr_i][:, keep_cols])
        xte = sc.transform(raw_full[te_i][:, keep_cols])
        ytr = raw_full[tr_i][:, drop_cols]
        reg = Ridge(alpha=alpha)
        reg.fit(xtr, ytr)
        X_imp[np.ix_(te_i, drop_cols)] = reg.predict(xte).astype(np.float32)

    # Measure patient-level Pearson r on imputed dropped mean channels
    rs = []
    for d in drop_idx:
        a = raw_full[:, d]
        b = X_imp[:, d]
        if np.std(a) > 1e-6 and np.std(b) > 1e-6:
            rs.append(float(np.corrcoef(a, b)[0, 1]))
    mean_r = float(np.mean(rs)) if rs else 0.0
    return X_imp, mean_r


def compute_fdr_table(clin_json_path: Path, os_key: str) -> dict[str, Any]:
    if not clin_json_path.exists():
        return {"error": f"Missing {clin_json_path}"}
    d = json.loads(clin_json_path.read_text(encoding="utf-8"))
    out = {}
    for proto in ("protocol1_full_panel", "protocol2_cross_panel_shift"):
        block = d.get(proto, {})
        names, pvals, hrs, cidxs = [], [], [], []
        for mname, mv in block.items():
            if not isinstance(mv, dict) or os_key not in mv:
                continue
            os_d = mv[os_key]
            if "multivar_p" not in os_d:
                continue
            names.append(mname)
            pvals.append(float(os_d["multivar_p"]))
            hrs.append(float(os_d["multivar_hr_per_sd"]))
            cidxs.append(float(os_d["c_index"]))
        qvals = benjamini_hochberg(pvals)
        out[proto] = {
            n: {
                "c_index": c,
                "multivar_hr": hr,
                "multivar_p": p,
                "bh_fdr_q": q,
                "fdr_sig_005": bool(q < 0.05),
            }
            for n, c, hr, p, q in zip(names, cidxs, hrs, pvals, qvals)
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair Clinical Shift Baselines + BH-FDR (CPU-only)")
    parser.add_argument(
        "--metabric-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/clinical_imc/metabric_prepared",
    )
    parser.add_argument(
        "--sorin-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/clinical_imc/sorin_luad_prepared",
    )
    parser.add_argument(
        "--metabric-json",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/runs/clinical_metabric/metabric_vpc_clinical.json",
    )
    parser.add_argument(
        "--sorin-json",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/runs/clinical_sorin/sorin_luad_clinical.json",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/runs/clinical_fair_baselines/fair_clinical_shift_and_fdr.json",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()

    results: dict[str, Any] = {}

    # =========================================================================
    # 1. METABRIC BREAST IMC (N=611, 36ch -> 24ch Shift)
    # =========================================================================
    print("\n=== [1/3] METABRIC Breast IMC (N=611): Fair 36->24ch Panel-Drop Baselines (CPU) ===", flush=True)
    mdir = Path(args.metabric_dir)
    m_clin = pd.read_csv(mdir / "metabric_clinical_patients.csv")
    mz = np.load(mdir / "metabric_clinical_niches.npz", allow_pickle=False)
    m_markers = [str(m) for m in mz["markers"].tolist()]
    m_drop_set = {canonicalize_marker(m) for m in DROPPED_PANEL_MARKERS}
    m_keep_idx = [i for i, m in enumerate(m_markers) if canonicalize_marker(m) not in m_drop_set]
    m_drop_idx = [i for i in range(len(m_markers)) if i not in m_keep_idx]

    m_rm, m_rs, m_rq = mz["pat_raw_mean"], mz["pat_raw_std"], mz["pat_raw_q75"]
    m_raw_full = np.concatenate([m_rm, m_rs, m_rq], axis=1)
    m_raw_inter = np.concatenate([m_rm[:, m_keep_idx], m_rs[:, m_keep_idx], m_rq[:, m_keep_idx]], axis=1)
    m_raw_imp, m_imp_r = build_oof_ridge_imputed_raw(
        m_rm, m_rs, m_rq, m_keep_idx, m_drop_idx, m_clin["os_event"].to_numpy(), alpha=10.0
    )
    print(f"  METABRIC OOF Ridge cross-marker imputation (12 dropped channels): mean patient r = {m_imp_r:.4f}", flush=True)

    results["metabric_611"] = {
        "n_patients": len(m_clin),
        "n_keep": len(m_keep_idx),
        "n_drop": len(m_drop_idx),
        "ridge_oof_dropped_patient_r": round(m_imp_r, 4),
        "Intersection_Retrained_Raw_24ch": eval_feature_set("Intersection Raw (24ch Retrained)", m_raw_inter, m_clin),
        "Ridge_Impute_Then_Predict_Raw": eval_feature_set(
            "Ridge Impute->Predict (36->24ch)", m_raw_full, m_clin, X_te=m_raw_imp
        ),
    }

    # =========================================================================
    # 2. SORIN LUAD IMC (N=416, 15ch -> 10ch Shift)
    # =========================================================================
    print("\n=== [2/3] Sorin LUAD IMC (N=416): Fair 15->10ch Panel-Drop Baselines (CPU) ===", flush=True)
    sdir = Path(args.sorin_dir)
    s_clin = pd.read_csv(sdir / "sorin_luad_patients.csv")
    sz = np.load(sdir / "sorin_luad_clinical_niches.npz", allow_pickle=False)
    s_markers = [str(m) for m in sz["markers"].tolist()]
    s_drop_set = {canonicalize_marker(m) for m in SORIN_DROPPED_MARKERS}
    s_keep_idx = [i for i, m in enumerate(s_markers) if canonicalize_marker(m) not in s_drop_set]
    s_drop_idx = [i for i in range(len(s_markers)) if i not in s_keep_idx]

    s_rm, s_rs, s_rq = sz["pat_raw_mean"], sz["pat_raw_std"], sz["pat_raw_q75"]
    s_raw_full = np.concatenate([s_rm, s_rs, s_rq], axis=1)
    s_raw_inter = np.concatenate([s_rm[:, s_keep_idx], s_rs[:, s_keep_idx], s_rq[:, s_keep_idx]], axis=1)
    s_raw_imp, s_imp_r = build_oof_ridge_imputed_raw(
        s_rm, s_rs, s_rq, s_keep_idx, s_drop_idx, s_clin["os_event"].to_numpy(), alpha=10.0
    )
    print(f"  Sorin LUAD OOF Ridge cross-marker imputation (5 dropped channels): mean patient r = {s_imp_r:.4f}", flush=True)

    results["sorin_luad_416"] = {
        "n_patients": len(s_clin),
        "n_keep": len(s_keep_idx),
        "n_drop": len(s_drop_idx),
        "ridge_oof_dropped_patient_r": round(s_imp_r, 4),
        "Intersection_Retrained_Raw_10ch": eval_sorin_all("Intersection Raw (10ch Retrained)", s_raw_inter, s_clin),
        "Ridge_Impute_Then_Predict_Raw": eval_sorin_all(
            "Ridge Impute->Predict (15->10ch)", s_raw_full, s_clin, X_te=s_raw_imp
        ),
    }

    # =========================================================================
    # 3. BENJAMINI-HOCHBERG FDR MULTIPLICITY AUDIT
    # =========================================================================
    print("\n=== [3/3] Benjamini-Hochberg FDR Multiplicity Correction ===", flush=True)
    results["bh_fdr_audit"] = {
        "sorin_luad_416": compute_fdr_table(Path(args.sorin_json), "OS"),
        "metabric_611_OS": compute_fdr_table(Path(args.metabric_json), "OS_10yr"),
        "metabric_611_RFS": compute_fdr_table(Path(args.metabric_json), "RFS"),
    }

    for cohort_lbl, blk in results["bh_fdr_audit"].items():
        if "error" in blk:
            print(f"  [warn] {cohort_lbl}: {blk['error']}", flush=True)
            continue
        print(f"\n--- BH-FDR ({cohort_lbl}) ---", flush=True)
        for proto, rows in blk.items():
            sig_rows = [(k, v) for k, v in rows.items() if v["bh_fdr_q"] < 0.05]
            print(f"  {proto} ({len(sig_rows)}/{len(rows)} survive BH-FDR q<0.05):", flush=True)
            for k, v in sorted(rows.items(), key=lambda x: x[1]["multivar_p"])[:8]:
                flag = "PASS" if v["fdr_sig_005"] else "n.s."
                print(
                    f"    {k:34s} | C={v['c_index']:.4f} | mvHR={v['multivar_hr']:.2f} | "
                    f"p={v['multivar_p']:.2e} | BH q={v['bh_fdr_q']:.2e} [{flag}]",
                    flush=True,
                )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
