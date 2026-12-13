#!/usr/bin/env python3
"""Item 3: Classical & non-foundation baselines on the exact same Pop!_OS shards.

Evaluates:
  1. raw_expression       : Raw single-cell protein expression X -> Linear Probe & kNN
  2. pca_64               : Single-cell PCA-64 -> Linear Probe & kNN
  3. spatial_knn_pca_64   : Cell + k=24 spatial neighbor mean expression + PCA-64 (strongest classical spatial baseline)
  4. in_cohort_ridge_imp  : Per-cohort linear Ridge regressor for 25% masked channels (within-panel reference)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.single_cell.data import CONTINUAL_STAGES, ZERO_SHOT_COHORT


def _load_cohort_split(
    shard_dir: Path,
    cohort: str,
    split: str,
    k_neighbors: int,
    max_cells: int,
    seed: int = 999,
) -> dict[str, Any] | None:
    fp = shard_dir / f"{cohort}_{split}.npz"
    if not fp.exists():
        return None
    z = np.load(fp, allow_pickle=False)
    x = z["X"].astype(np.float32)
    knn = z["knn_idx"]
    n = len(x)
    rng = np.random.default_rng(seed)
    if n > max_cells:
        sel = np.sort(rng.choice(n, size=max_cells, replace=False))
    else:
        sel = np.arange(n)

    k = min(k_neighbors, knn.shape[1])
    nbr_idx = knn[sel, :k]
    x_center = x[sel]
    x_nbr_mean = x[nbr_idx].mean(axis=1)
    x_spatial = np.concatenate([x_center, x_nbr_mean], axis=1)

    return {
        "x_raw": x_center,
        "x_spatial": x_spatial,
        "markers": [str(m) for m in z["markers"].tolist()],
        "cell_type": z["cell_type"][sel] if "cell_type" in z else np.full(len(sel), -1),
        "subtype": z["subtype"][sel] if "subtype" in z else np.full(len(sel), -1),
        "clinical": z["clinical"][sel] if "clinical" in z else np.full(len(sel), -1),
        "cohort_id": np.full(len(sel), int(z["cohort_id"]), dtype=np.int32),
    }


def _probe(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray) -> tuple[float, float]:
    m_tr, m_va = y_tr >= 0, y_va >= 0
    if m_tr.sum() < 20 or m_va.sum() < 10:
        return -1.0, -1.0
    tr_cls = np.unique(y_tr[m_tr])
    va_cls = np.unique(y_va[m_va])
    if len(np.intersect1d(tr_cls, va_cls)) < 2 or len(tr_cls) > 50:
        return -1.0, -1.0

    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_tr[m_tr])
    xva = scaler.transform(x_va[m_va])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(xtr, y_tr[m_tr])
        pred = clf.predict(xva)
        f1 = float(f1_score(y_va[m_va], pred, average="macro", zero_division=0))

        knn = KNeighborsClassifier(n_neighbors=min(15, max(3, int(m_tr.sum() // 20))), metric="cosine")
        knn.fit(xtr, y_tr[m_tr])
        knn_f1 = float(f1_score(y_va[m_va], knn.predict(xva), average="macro", zero_division=0))
    return f1, knn_f1


def _within_cohort_ridge_imputation(x_tr: np.ndarray, x_va: np.ndarray, seed: int = 777) -> float:
    """In-cohort supervised Ridge imputation (cannot transfer zero-shot across unseen panels)."""
    rng = np.random.default_rng(seed)
    m = x_tr.shape[1]
    n_mask = max(1, int(round(m * 0.25)))
    masked_cols = np.sort(rng.choice(m, size=n_mask, replace=False))
    obs_cols = np.array([i for i in range(m) if i not in set(masked_cols.tolist())])
    if len(obs_cols) < 2:
        return 0.0

    reg = Ridge(alpha=1.0)
    reg.fit(x_tr[:, obs_cols], x_tr[:, masked_cols])
    pred = reg.predict(x_va[:, obs_cols]).reshape(-1)
    targ = x_va[:, masked_cols].reshape(-1)
    pred = pred - pred.mean()
    targ = targ - targ.mean()
    denom = float(np.linalg.norm(pred) * np.linalg.norm(targ)) + 1e-8
    return float(np.dot(pred, targ) / denom)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classical single-cell & spatial baselines.")
    parser.add_argument(
        "--shard-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/shards",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/runs/paper_baselines",
    )
    parser.add_argument("--k-neighbors", type=int, default=24)
    parser.add_argument("--max-eval-cells", type=int, default=2000)
    args = parser.parse_args()

    shard_dir = Path(args.shard_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_cohorts = [c for st in CONTINUAL_STAGES for c in st["cohorts"]] + [ZERO_SHOT_COHORT]
    methods = ["raw_expression", "pca_64", "spatial_knn_pca_64"]
    per_method: dict[str, dict[str, Any]] = {m: {"cohorts": {}} for m in methods}

    # Build shared union marker matrix for cross-cohort batch integration baseline
    union_markers: list[str] = []
    loaded_tr: dict[str, dict[str, Any]] = {}
    loaded_va: dict[str, dict[str, Any]] = {}
    for c in all_cohorts:
        tr = _load_cohort_split(shard_dir, c, "train", args.k_neighbors, args.max_eval_cells, seed=999)
        va = _load_cohort_split(shard_dir, c, "val", args.k_neighbors, args.max_eval_cells, seed=999)
        if tr is None or va is None:
            continue
        loaded_tr[c] = tr
        loaded_va[c] = va
        for m in tr["markers"]:
            if m not in union_markers:
                union_markers.append(m)

    # Evaluate per-cohort supervised probes & in-cohort Ridge imputation
    ridge_imp: dict[str, float] = {}
    for c, tr in loaded_tr.items():
        va = loaded_va[c]
        ridge_imp[c] = _within_cohort_ridge_imputation(tr["x_raw"], va["x_raw"])

        n_comp_raw = min(64, tr["x_raw"].shape[1], tr["x_raw"].shape[0] - 1)
        pca_raw = PCA(n_components=n_comp_raw, random_state=42).fit(tr["x_raw"])
        n_comp_sp = min(64, tr["x_spatial"].shape[1], tr["x_spatial"].shape[0] - 1)
        pca_sp = PCA(n_components=n_comp_sp, random_state=42).fit(tr["x_spatial"])

        feats = {
            "raw_expression": (tr["x_raw"], va["x_raw"]),
            "pca_64": (pca_raw.transform(tr["x_raw"]), pca_raw.transform(va["x_raw"])),
            "spatial_knn_pca_64": (pca_sp.transform(tr["x_spatial"]), pca_sp.transform(va["x_spatial"])),
        }
        for m_name, (ftr, fva) in feats.items():
            rec: dict[str, float] = {"within_cohort_ridge_r": ridge_imp[c]}
            for lkey in ("cell_type", "subtype", "clinical"):
                f1, kf1 = _probe(ftr, tr[lkey], fva, va[lkey])
                if f1 >= 0.0:
                    rec[f"{lkey}_f1"] = f1
                    rec[f"{lkey}_knn_f1"] = kf1
            per_method[m_name]["cohorts"][c] = rec

    # Cross-cohort Batch Integration on shared zero-padded union marker space (PCA-64)
    marker_to_idx = {m: i for i, m in enumerate(union_markers)}
    uxs, uys, ucs = [], [], []
    for c, va in loaded_va.items():
        n = min(600, len(va["x_raw"]))
        mat = np.zeros((n, len(union_markers)), dtype=np.float32)
        for j, mk in enumerate(va["markers"]):
            mat[:, marker_to_idx[mk]] = va["x_raw"][:n, j]
        uxs.append(mat)
        uys.append(va["cell_type"][:n])
        ucs.append(va["cohort_id"][:n])
    ux = np.concatenate(uxs, axis=0)
    uy = np.concatenate(uys, axis=0)
    uc = np.concatenate(ucs, axis=0)
    ux_pca = PCA(n_components=min(64, ux.shape[1]), random_state=42).fit_transform(StandardScaler().fit_transform(ux))
    valid = uy >= 0
    bio_raw = 0.5 * (float(silhouette_score(ux_pca[valid], uy[valid], metric="cosine")) + 1.0)
    batch_raw = float(max(0.0, 1.0 - abs(float(silhouette_score(ux_pca, uc, metric="cosine")))))
    union_batch_int = 0.5 * (bio_raw + batch_raw)

    # Summarize table
    seen_cohorts = [c for st in CONTINUAL_STAGES for c in st["cohorts"]]
    summary_rows: list[dict[str, Any]] = []
    md_lines = [
        "# Classical Single-Cell & Spatial Baselines (Non-Foundation Reference)",
        "",
        "> Note: Classical per-cohort baselines cannot perform zero-shot cross-panel imputation or transfer across mismatched antibody panels.",
        "",
        "| Baseline | ZS Skin CT F1 (In-Cohort Probe) | Seen CT F1 | Breast Sub2 (22-cls) F1 | Brain Tx F1 | In-Cohort Ridge Imp r* | Union-PCA Batch Int |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_name in methods:
        coh = per_method[m_name]["cohorts"]
        zs_f1 = coh.get(ZERO_SHOT_COHORT, {}).get("cell_type_f1", 0.0)
        seen_ct = float(
            np.mean([coh[c]["cell_type_f1"] for c in seen_cohorts if c in coh and "cell_type_f1" in coh[c]])
        )
        b_sub = coh.get("IMC_human_Breast_breast_Cords-33", {}).get("subtype_f1", 0.0)
        br_tx = coh.get("CODEX_human_Brain_glioma_f9hfcfyt93-1", {}).get("clinical_f1", 0.0)
        r_skin = ridge_imp.get(ZERO_SHOT_COHORT, 0.0)
        row = {
            "method": m_name,
            "zs_skin_ct_f1": zs_f1,
            "seen_ct_f1_mean": seen_ct,
            "breast_subtype2_f1": b_sub,
            "brain_treatment_f1": br_tx,
            "within_cohort_ridge_skin_r": r_skin,
            "batch_integration": union_batch_int,
        }
        summary_rows.append(row)
        md_lines.append(
            f"| `{m_name}` | {zs_f1:.3f} | {seen_ct:.3f} | {b_sub:.3f} | {br_tx:.3f} | {r_skin:.3f} | {union_batch_int:.3f} |"
        )

    md = "\n".join(md_lines) + "\n"
    (out_dir / "classical_baselines.md").write_text(md, encoding="utf-8")
    with (out_dir / "classical_baselines.json").open("w", encoding="utf-8") as f:
        json.dump({"summary": summary_rows, "details": per_method}, f, indent=2)
    print(md)


if __name__ == "__main__":
    main()
