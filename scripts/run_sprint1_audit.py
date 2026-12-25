"""Sprint 1A Reviewer-Proofing Audit Suite on Pop!_OS.

Runs three decisive, apples-to-apples multi-seed suites (Seeds 42, 43, 44):
  A1. Complete Factorial Component Ablation + GPM + 5% Experience Replay
      (identical low-rank backbone across all runs to isolate VMD vs SVD vs Orth vs JEPA vs xmodal vs backbone).
  A2. Properly Converged, Matched-Architecture Joint Oracle (4, 12, and 20 epochs).
  A3. True Held-Out-Protein ESM-2 Grounding Test (10 proteins completely removed from ALL training stages)
      comparing Frozen ESM-2 vs Pure Random vs Learned ID Embeddings, plus supervised Ridge & HistGBM
      within-cohort regression baselines for marker imputation.

Saves incremental results after every run to `--out-json` so progress is never lost.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from spatial_kd.data.marker_vocab import canonicalize_marker
from spatial_kd.single_cell.continual import run_continual_method
from spatial_kd.single_cell.data import ZERO_SHOT_COHORT


def _agg(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    if not vals:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


def run_supervised_regression_imputation_baselines(
    shard_dir: Path,
    cohort_name: str,
    target_markers: list[str],
    max_train_cells: int = 8000,
    max_val_cells: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Within-cohort supervised Ridge & HistGBM baselines predicting target markers from remaining measured markers.

    NOTE: This is a supervised *in-cohort* upper comparator (fitted on train FOVs of the target cohort where
    those markers ARE measured), contrasted against zero-shot cross-cohort imputation where target markers
    are never measured in the target cohort (or never seen anywhere during training).
    """
    tr_path = shard_dir / f"{cohort_name}_train.npz"
    va_path = shard_dir / f"{cohort_name}_val.npz"
    z_tr = np.load(tr_path, allow_pickle=False)
    z_va = np.load(va_path, allow_pickle=False)

    X_tr = z_tr["X"].astype(np.float32)
    X_va = z_va["X"].astype(np.float32)
    markers = [canonicalize_marker(str(m)) for m in z_tr["markers"].tolist()]
    target_set = {canonicalize_marker(m) for m in target_markers}

    rng = np.random.default_rng(seed)
    if len(X_tr) > max_train_cells:
        idx = rng.choice(len(X_tr), size=max_train_cells, replace=False)
        X_tr = X_tr[idx]
    if len(X_va) > max_val_cells:
        idx = rng.choice(len(X_va), size=max_val_cells, replace=False)
        X_va = X_va[idx]

    target_idx = [i for i, m in enumerate(markers) if m in target_set]
    feat_idx = [i for i, m in enumerate(markers) if m not in target_set]

    scaler = StandardScaler()
    F_tr = scaler.fit_transform(X_tr[:, feat_idx])
    F_va = scaler.transform(X_va[:, feat_idx])

    ridge_per_marker: dict[str, float] = {}
    gbm_per_marker: dict[str, float] = {}
    ridge_preds, gbm_preds, trues = [], [], []

    for midx in target_idx:
        mname = markers[midx]
        y_tr = X_tr[:, midx]
        y_va = X_va[:, midx]
        trues.append(y_va)

        reg = Ridge(alpha=10.0)
        reg.fit(F_tr, y_tr)
        pr = reg.predict(F_va)
        ridge_preds.append(pr)
        ridge_per_marker[mname] = (
            float(np.corrcoef(pr, y_va)[0, 1]) if np.std(pr) > 1e-8 and np.std(y_va) > 1e-8 else 0.0
        )

        gbm = HistGradientBoostingRegressor(max_iter=100, max_depth=6, random_state=seed)
        gbm.fit(F_tr, y_tr)
        pg = gbm.predict(F_va)
        gbm_preds.append(pg)
        gbm_per_marker[mname] = (
            float(np.corrcoef(pg, y_va)[0, 1]) if np.std(pg) > 1e-8 and np.std(y_va) > 1e-8 else 0.0
        )

    y_all = np.concatenate(trues)
    r_all = np.concatenate(ridge_preds)
    g_all = np.concatenate(gbm_preds)

    # Also compute leave-25%-random-channels Ridge on ALL markers (matching standard evaluation mask ratio)
    return {
        "cohort": cohort_name,
        "n_train_cells": int(len(X_tr)),
        "n_val_cells": int(len(X_va)),
        "n_features": int(len(feat_idx)),
        "target_markers": [markers[i] for i in target_idx],
        "ridge_incohort_r_mean": float(np.mean(list(ridge_per_marker.values()))),
        "ridge_incohort_r_pooled": float(np.corrcoef(r_all, y_all)[0, 1]),
        "ridge_per_marker_r": ridge_per_marker,
        "histgbm_incohort_r_mean": float(np.mean(list(gbm_per_marker.values()))),
        "histgbm_incohort_r_pooled": float(np.corrcoef(g_all, y_all)[0, 1]),
        "histgbm_per_marker_r": gbm_per_marker,
    }


def select_heldout_proteins(shard_dir: Path, cohort_name: str, n_holdout: int = 10) -> list[str]:
    """Select biologically diverse canonical proteins present in ZERO_SHOT_COHORT to hold out from ALL training."""
    preferred = [
        "CD3", "CD8A", "CD20", "CD68", "FOXP3", "PD1", "PDL1", "KI67",
        "PANCK", "VIM", "SMA", "CD31", "CD4", "CD45", "HLADR", "ECAD",
        "CD163", "CD11C", "GZMB", "PCNA",
    ]
    z = np.load(shard_dir / f"{cohort_name}_val.npz", allow_pickle=False)
    avail = [canonicalize_marker(str(m)) for m in z["markers"].tolist()]
    avail_set = set(avail)
    chosen = [m for m in preferred if m in avail_set][:n_holdout]
    if len(chosen) < n_holdout:
        for m in avail:
            if m not in chosen and m not in ("DNA", "H3"):
                chosen.append(m)
            if len(chosen) >= n_holdout:
                break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint 1A Reviewer-Proofing Audit Suite")
    parser.add_argument("--shard-dir", type=str, required=True)
    parser.add_argument("--esm2-path", type=str, required=True)
    parser.add_argument("--work-dir", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--parts", type=str, nargs="+", default=["A1", "A2", "A3"])
    parser.add_argument("--only-configs", type=str, nargs="*", default=[], help="Optional subset of config names to prioritize first.")
    args = parser.parse_args()

    shard_dir = Path(args.shard_dir)
    work_dir = Path(args.work_dir)
    out_json = Path(args.out_json)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Load existing partial results if resuming
    results: dict[str, Any] = {}
    if out_json.exists():
        with out_json.open("r", encoding="utf-8") as f:
            results = json.load(f)
    results.setdefault("meta", {"seeds": args.seeds, "shard_dir": str(shard_dir)})
    results.setdefault("A1_factorial", {})
    results.setdefault("A2_oracle_convergence", {})
    results.setdefault("A3_heldout_proteins", {})

    base_kwargs = dict(
        shard_dir=shard_dir,
        esm2_path=args.esm2_path,
        d_model=256,
        depth=5,
        num_heads=8,
        kd_rank=32,
        k_neighbors=24,
        max_cells_per_cohort=16000,
        max_eval_cells=2000,
        epochs_per_stage=4,
        batch_size=96,
        lr=4e-4,
    )

    only_set = set(args.only_configs)

    def _run_if_missing(section: str, exp_name: str, method_spec: str, ablation_cfg: dict[str, Any], seed: int) -> dict[str, Any] | None:
        if only_set and exp_name not in only_set:
            return None
        sec = results[section]
        sec.setdefault(exp_name, {"per_seed": {}})
        skey = str(seed)
        if skey in sec[exp_name]["per_seed"]:
            print(f"[SKIP] {section}/{exp_name} seed={seed} (already cached)", flush=True)
            return sec[exp_name]["per_seed"][skey]

        t0 = time.perf_counter()
        print(f"\n[RUN] {section}/{exp_name} (seed={seed}) ...", flush=True)
        cfg = {**ablation_cfg, "save_checkpoint": False}
        rep = run_continual_method(
            method_spec=method_spec,
            output_dir=work_dir / section / f"seed_{seed}",
            seed=seed,
            ablation_cfg=cfg,
            **base_kwargs,
        )
        summ = rep["summary"]
        sec[exp_name]["per_seed"][skey] = summ

        # Recompute aggregate stats over completed seeds
        rows = list(sec[exp_name]["per_seed"].values())
        agg = {}
        for k in (
            "zs_skin_ct_f1", "zs_skin_imp_r", "seen_ct_f1_mean", "seen_imp_r_mean",
            "breast_subtype2_f1", "bwt_imp_r", "bwt_ct_f1", "fwt_zs_imp_r", "fwt_zs_ct_f1",
            "batch_integration", "scib_bio_asw", "scib_batch_asw", "scib_ilisi", "scib_clisi",
            "scib_overall", "composite_score", "elapsed_sec",
        ):
            agg[k] = _agg(rows, k)
        if rows and rows[0].get("heldout_protein_eval"):
            ho_rows = [r["heldout_protein_eval"] for r in rows if r.get("heldout_protein_eval")]
            agg["heldout_r_mean"] = _agg(ho_rows, "heldout_r_mean")
            agg["heldout_r_pooled"] = _agg(ho_rows, "heldout_r_pooled")
            agg["seen_r_pooled"] = _agg(ho_rows, "seen_r_pooled")
        sec[exp_name]["aggregate"] = agg
        _save_json(out_json, results)

        dt = time.perf_counter() - t0
        ho_str = ""
        if summ.get("heldout_protein_eval"):
            ho = summ["heldout_protein_eval"]
            ho_str = f" | HO_r={ho['heldout_r_mean']:.3f} (seen={ho['seen_r_pooled']:.3f})"
        print(
            f"[DONE] {section}/{exp_name} seed={seed} ({dt:.1f}s) | "
            f"ZS_F1={summ['zs_skin_ct_f1']:.3f} ZS_Imp={summ['zs_skin_imp_r']:.3f} "
            f"Seen_CT={summ['seen_ct_f1_mean']:.3f} BWT_Imp={summ['bwt_imp_r']:+.3f} "
            f"scIB={summ['scib_overall']:.3f} Comp={summ['composite_score']:.4f}{ho_str}",
            flush=True,
        )
        return summ

    # =========================================================================
    # PART A1: Complete Factorial Component Ablation + GPM + 5% Replay Buffer
    # (ALL on matched low_rank_backbone=True except explicit dense comparator!)
    # =========================================================================
    if "A1" in args.parts:
        base_off = dict(
            low_rank_backbone=True,
            use_vmd=False,
            use_svd_kd=False,
            use_full_kd=False,
            use_orth=False,
            use_jepa=False,
            use_xmodal_esm2=False,
            use_ewc=False,
            use_gpm=False,
            replay_ratio=0.0,
        )
        a1_specs: list[tuple[str, str, dict[str, Any]]] = [
            ("naive_ft_lr",          "naive_ft_lr",          {**base_off}),
            ("ewc_lr",               "ewc_lr",               {**base_off, "use_ewc": True}),
            ("gpm_lr",               "gpm_lr",               {**base_off, "use_gpm": True}),
            ("lwf_full_kd_lr",       "lwf_full_kd_lr",       {**base_off, "use_full_kd": True}),
            ("svd_only_lr",          "svd_only_lr",          {**base_off, "use_svd_kd": True}),
            ("orth_only_lr",         "orth_only_lr",         {**base_off, "use_orth": True}),
            ("jepa_only_lr",         "jepa_only_lr",         {**base_off, "use_jepa": True}),
            ("xmodal_only_lr",       "xmodal_only_lr",       {**base_off, "use_xmodal_esm2": True}),
            ("vmd_only_lr",          "vmd_only_lr",          {**base_off, "use_vmd": True}),
            ("vmd_plus_svd_lr",      "vmd_plus_svd_lr",      {**base_off, "use_vmd": True, "use_svd_kd": True}),
            ("vmd_plus_orth_lr",     "vmd_plus_orth_lr",     {**base_off, "use_vmd": True, "use_orth": True}),
            ("vmd_plus_jepa_lr",     "vmd_plus_jepa_lr",     {**base_off, "use_vmd": True, "use_jepa": True}),
            ("vmd_plus_xmodal_lr",   "vmd_plus_xmodal_lr",   {**base_off, "use_vmd": True, "use_xmodal_esm2": True}),
            ("full_no_jepa_lr",      "full_no_jepa_lr",      {**base_off, "use_vmd": True, "use_svd_kd": True, "use_orth": True, "use_xmodal_esm2": True}),
            ("full_no_xmodal_lr",    "full_no_xmodal_lr",    {**base_off, "use_vmd": True, "use_svd_kd": True, "use_orth": True, "use_jepa": True}),
            ("full_spatial_cl_kd_lr","full_spatial_cl_kd_lr",{**base_off, "use_vmd": True, "use_svd_kd": True, "use_orth": True, "use_jepa": True, "use_xmodal_esm2": True}),
            ("full_spatial_cl_dense","full_spatial_cl_dense",{**base_off, "low_rank_backbone": False, "use_vmd": True, "use_svd_kd": True, "use_orth": True, "use_jepa": True, "use_xmodal_esm2": True}),
            ("er_replay_5pct_lr",    "er_replay_5pct_lr",    {**base_off, "replay_ratio": 0.05}),
            ("vmd_plus_replay5_lr",  "vmd_plus_replay5_lr",  {**base_off, "use_vmd": True, "replay_ratio": 0.05}),
        ]
        for exp_name, mspec, cfg in a1_specs:
            for s in args.seeds:
                _run_if_missing("A1_factorial", exp_name, mspec, cfg, seed=s)

    # =========================================================================
    # PART A2: Properly Converged, Matched-Architecture Joint Oracle
    # =========================================================================
    if "A2" in args.parts:
        oracle_base = dict(
            low_rank_backbone=True,
            use_vmd=False,
            use_svd_kd=False,
            use_full_kd=False,
            use_orth=False,
            use_jepa=True,
            use_xmodal_esm2=True,
        )
        for ep in (4, 12, 20):
            exp_name = f"joint_oracle_{ep}ep_lr"
            for s in args.seeds:
                _run_if_missing(
                    "A2_oracle_convergence",
                    exp_name,
                    "joint_oracle",
                    {**oracle_base, "oracle_epochs": ep},
                    seed=s,
                )

    # =========================================================================
    # PART A3: True Held-Out-Protein ESM-2 Grounding Test + Regression Baselines
    # =========================================================================
    if "A3" in args.parts:
        heldout_markers = select_heldout_proteins(shard_dir, ZERO_SHOT_COHORT, n_holdout=10)
        results["A3_heldout_proteins"]["heldout_markers"] = heldout_markers
        print(f"\n[A3] Held-out proteins removed from ALL 6 training cohorts: {heldout_markers}", flush=True)

        # Supervised in-cohort regression baselines (Ridge & HistGBM)
        if "supervised_incohort_regression" not in results["A3_heldout_proteins"]:
            print("[A3] Running within-cohort supervised Ridge & HistGBM baselines...", flush=True)
            reg_res = run_supervised_regression_imputation_baselines(
                shard_dir=shard_dir,
                cohort_name=ZERO_SHOT_COHORT,
                target_markers=heldout_markers,
                seed=42,
            )
            results["A3_heldout_proteins"]["supervised_incohort_regression"] = reg_res
            _save_json(out_json, results)
            print(
                f"[A3] Supervised in-cohort Ridge r={reg_res['ridge_incohort_r_mean']:.3f}, "
                f"HistGBM r={reg_res['histgbm_incohort_r_mean']:.3f}",
                flush=True,
            )

        base_ho = dict(
            low_rank_backbone=True,
            use_vmd=True,
            use_svd_kd=False,
            use_full_kd=False,
            use_orth=False,
            use_jepa=False,
            use_xmodal_esm2=False,
            exclude_train_markers=heldout_markers,
        )
        a3_specs: list[tuple[str, str, dict[str, Any]]] = [
            ("vmd_only_esm2",   "vmd_ho_esm2",    {**base_ho, "plm_mode": "esm2"}),
            ("vmd_only_random", "vmd_ho_random",  {**base_ho, "plm_mode": "random"}),
            ("vmd_only_learned","vmd_ho_learned", {**base_ho, "plm_mode": "learned"}),
            ("full_esm2",       "full_ho_esm2",   {**base_ho, "use_svd_kd": True, "use_orth": True, "use_jepa": True, "use_xmodal_esm2": True, "plm_mode": "esm2"}),
            ("full_random",     "full_ho_random", {**base_ho, "use_svd_kd": True, "use_orth": True, "use_jepa": True, "use_xmodal_esm2": True, "plm_mode": "random"}),
            ("full_learned",    "full_ho_learned",{**base_ho, "use_svd_kd": True, "use_orth": True, "use_jepa": True, "use_xmodal_esm2": True, "plm_mode": "learned"}),
        ]
        for exp_name, mspec, cfg in a3_specs:
            for s in args.seeds:
                _run_if_missing("A3_heldout_proteins", exp_name, mspec, cfg, seed=s)

    print("\n================ SPRINT 1A AUDIT COMPLETE ================", flush=True)
    for sec_name in ("A1_factorial", "A2_oracle_convergence", "A3_heldout_proteins"):
        print(f"\n--- {sec_name} ---", flush=True)
        for ename, edata in results.get(sec_name, {}).items():
            if not isinstance(edata, dict) or "aggregate" not in edata:
                continue
            a = edata["aggregate"]
            extra = ""
            if "heldout_r_mean" in a:
                extra = f" | HO_r={a['heldout_r_mean']['mean']:.3f}±{a['heldout_r_mean']['std']:.3f} (seen={a['seen_r_pooled']['mean']:.3f})"
            print(
                f"  {ename:24s} | ZS_F1={a['zs_skin_ct_f1']['mean']:.3f}±{a['zs_skin_ct_f1']['std']:.3f} "
                f"| ZS_Imp={a['zs_skin_imp_r']['mean']:.3f}±{a['zs_skin_imp_r']['std']:.3f} "
                f"| Seen_CT={a['seen_ct_f1_mean']['mean']:.3f} "
                f"| BWT_Imp={a['bwt_imp_r']['mean']:+.3f}±{a['bwt_imp_r']['std']:.3f} "
                f"| scIB={a['scib_overall']['mean']:.3f} "
                f"| Comp={a['composite_score']['mean']:.4f}±{a['composite_score']['std']:.4f}{extra}",
                flush=True,
            )


if __name__ == "__main__":
    main()
