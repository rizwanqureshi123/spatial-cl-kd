#!/usr/bin/env python3
"""Prepare METABRIC Breast Cancer IMC (Danenberg et al., Nature Genetics 2022) for Patient-Level Clinical Evaluation.

Builds a clean, patient-indexed spatial-niche dataset matching SpatialCL-KD's exact input format:
  1. Joins SingleCells.csv (~1.12M cells, 794 TMA cores) with cBioPortal METABRIC patient & sample clinical tables
     (611 matched patients with 10-yr OS, RFS, ER, PR [unmeasured in IMC!], HER2, PAM50/Claudin, Grade, Stage, Age).
  2. Canonicalizes all 37 biological protein channels via MarkerVocabulary (averaging duplicate HER2 clones,
     excluding DNA1/DNA2 nuclear dyes), verifies 100% ESM-2 cache coverage, applies arcsinh(x/5) + clipped z-score.
  3. Builds exact 24-NN spatial graphs per TMA core (ImageNumber) on ALL cells in each core BEFORE subsampling
     up to `--max-cells-per-patient` cells per patient, preserving intact local microenvironment geometry.
  4. Saves:
       - metabric_clinical_niches.npz  (compact float16 expression, coords, core-local knn_idx, patient_idx, cell_phenotype)
       - metabric_clinical_patients.csv (611-row patient clinical table aligned to patient_idx 0..N-1)
       - metabric_prep_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from spatial_kd.data.marker_vocab import MarkerVocabulary, canonicalize_marker

# Columns in Danenberg et al. SingleCells.csv that are protein measurements (excluding DNA1/DNA2)
RAW_PROTEIN_COLS = [
    "Histone H3", "SMA", "CK5", "CD38", "HLA-DR", "CK8-18", "CD15", "FSP1",
    "CD163", "ICOS", "OX40", "CD68", "HER2 (3B5)", "CD3", "Podoplanin", "CD11c",
    "PD-1", "GITR", "CD16", "HER2 (D8F12)", "CD45RA", "B2M", "CD45RO", "FOXP3",
    "CD20", "ER", "CD8", "CD57", "Ki-67", "PDGFRB", "Caveolin-1", "CD4",
    "CD31-vWF", "CXCL12", "HLA-ABC", "panCK", "c-Caspase3",
]


def parse_event_col(series: pd.Series) -> np.ndarray:
    """Convert cBioPortal '1:DECEASED' / '0:LIVING' or '1:Recurred' / '0:Not Recurred' to binary int (-1 if missing)."""
    out = np.full(len(series), -1, dtype=np.int32)
    for i, val in enumerate(series):
        if pd.isna(val):
            continue
        s = str(val).strip()
        if s.startswith("1"):
            out[i] = 1
        elif s.startswith("0"):
            out[i] = 0
    return out


def parse_binary_pos_neg(series: pd.Series) -> np.ndarray:
    out = np.full(len(series), -1, dtype=np.int32)
    for i, val in enumerate(series):
        if pd.isna(val):
            continue
        s = str(val).strip().lower()
        if s in ("positive", "pos", "1", "true"):
            out[i] = 1
        elif s in ("negative", "neg", "0", "false"):
            out[i] = 0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare METABRIC IMC clinical spatial-niche shards.")
    parser.add_argument(
        "--metabric-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/clinical_imc/metabric",
    )
    parser.add_argument(
        "--esm2-path",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/clinical_imc/metabric_prepared",
    )
    parser.add_argument("--k-neighbors", type=int, default=24)
    parser.add_argument("--max-cells-per-patient", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    mdir = Path(args.metabric_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading METABRIC clinical patient & sample tables...", flush=True)
    pat = pd.read_csv(mdir / "data_clinical_patient.txt", sep="\t", comment="#")
    smp = pd.read_csv(mdir / "data_clinical_sample.txt", sep="\t", comment="#")
    clin = pat.merge(smp, on="PATIENT_ID", how="left").drop_duplicates(subset=["PATIENT_ID"])

    print("[2/5] Loading SingleCells.csv (~1.12M cells)...", flush=True)
    sc_path = mdir / "toPublicRepository" / "SingleCells.csv"
    usecols = ["ImageNumber", "metabric_id", "cellPhenotype", "is_tumour", "Location_Center_X", "Location_Center_Y"] + RAW_PROTEIN_COLS
    df = pd.read_csv(sc_path, usecols=usecols)
    print(f"      Loaded {len(df):,} raw cells across {df['metabric_id'].nunique()} IMC patients.", flush=True)

    # Filter strictly to patients present in clinical metadata
    valid_pids = sorted(set(df["metabric_id"].dropna().unique()) & set(clin["PATIENT_ID"].dropna().unique()))
    df = df[df["metabric_id"].isin(valid_pids)].reset_index(drop=True)
    clin = clin[clin["PATIENT_ID"].isin(valid_pids)].copy()
    clin["patient_idx"] = clin["PATIENT_ID"].map({pid: i for i, pid in enumerate(valid_pids)})
    clin = clin.sort_values("patient_idx").reset_index(drop=True)

    # Parse clean clinical target columns
    clin["os_event"] = parse_event_col(clin["OS_STATUS"])
    clin["os_months"] = pd.to_numeric(clin["OS_MONTHS"], errors="coerce")
    clin["rfs_event"] = parse_event_col(clin["RFS_STATUS"])
    clin["rfs_months"] = pd.to_numeric(clin["RFS_MONTHS"], errors="coerce")
    clin["er_pos"] = parse_binary_pos_neg(clin["ER_STATUS"])
    clin["pr_pos"] = parse_binary_pos_neg(clin["PR_STATUS"])
    clin["her2_pos"] = parse_binary_pos_neg(clin["HER2_STATUS"])
    clin["grade_num"] = pd.to_numeric(clin["GRADE"], errors="coerce")
    clin["grade_high"] = np.where(clin["grade_num"].isna(), -1, (clin["grade_num"] >= 3.0).astype(np.int32))
    clin["stage_num"] = pd.to_numeric(clin["TUMOR_STAGE"], errors="coerce")
    clin["age_dx"] = pd.to_numeric(clin["AGE_AT_DIAGNOSIS"], errors="coerce")

    print(f"      Retained {len(df):,} cells across {len(valid_pids)} matched clinical patients.", flush=True)

    print("[3/5] Canonicalizing markers, checking ESM-2 coverage, and normalizing expression...", flush=True)
    # Group raw columns by canonical name (merges HER2 (3B5) & HER2 (D8F12) -> HER2 cleanly)
    canon_groups: dict[str, list[str]] = {}
    for col in RAW_PROTEIN_COLS:
        c = canonicalize_marker(col)
        canon_groups.setdefault(c, []).append(col)

    canon_markers = list(canon_groups.keys())
    vocab = MarkerVocabulary(plm_dim=640)
    vocab.load_esm2_npz(args.esm2_path)
    esm2_keys = set(np.load(args.esm2_path, allow_pickle=False).files)
    esm2_canon = {canonicalize_marker(k) for k in esm2_keys}
    matched_esm2 = [m for m in canon_markers if m in esm2_canon]
    missing_esm2 = [m for m in canon_markers if m not in esm2_canon]
    print(f"      Canonical markers ({len(canon_markers)}): {len(matched_esm2)}/{len(canon_markers)} in ESM-2 cache.", flush=True)
    if missing_esm2:
        print(f"      Missing from ESM-2 cache (will use fallback unless added): {missing_esm2}", flush=True)

    # Build [N, M] arcsinh(x/5) matrix then per-marker clipped z-score
    x_cols = []
    for c in canon_markers:
        raw_cols = canon_groups[c]
        arr = df[raw_cols].to_numpy(dtype=np.float32)
        if arr.shape[1] > 1:
            arr = np.nanmean(arr, axis=1)
        else:
            arr = arr[:, 0]
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = np.arcsinh(np.clip(arr, 0.0, None) / 5.0)
        x_cols.append(arr)
    X_all = np.stack(x_cols, axis=1).astype(np.float32)  # [N, M]

    mu = X_all.mean(axis=0, keepdims=True)
    sd = X_all.std(axis=0, keepdims=True) + 1e-6
    X_all = np.clip((X_all - mu) / sd, -5.0, 5.0).astype(np.float16)

    coords_all = df[["Location_Center_X", "Location_Center_Y"]].to_numpy(dtype=np.float32)
    pid_to_idx = {pid: i for i, pid in enumerate(valid_pids)}
    patient_idx_all = df["metabric_id"].map(pid_to_idx).to_numpy(dtype=np.int32)
    img_ids_all = df["ImageNumber"].to_numpy(dtype=np.int32)

    pheno_cats = sorted(df["cellPhenotype"].dropna().unique().tolist())
    pheno_to_id = {p: i for i, p in enumerate(pheno_cats)}
    pheno_id_all = df["cellPhenotype"].map(pheno_to_id).fillna(-1).to_numpy(dtype=np.int32)

    print(f"[4/5] Building exact {args.k_neighbors}-NN spatial niches per TMA core & subsampling <= {args.max_cells_per_patient} anchors/patient...", flush=True)
    # Build per-core kNN on ALL cells in each core, then store compact anchor niches (center + K-1 neighbors)
    # Storing anchor niches as [N_anchors, K] indices into kept cells (or keeping full core cells for sampled anchors)
    # Even cleaner: for each patient, select up to max_cells_per_patient anchor cells, include their K-1 neighbors
    # in the stored cell table so every anchor has 100% EXACT full-tissue spatial neighbors!
    rng = np.random.default_rng(args.seed)
    k_nn = args.k_neighbors

    # Step 4a: Compute full-core kNN indices (global indices into df)
    global_knn = np.zeros((len(df), k_nn), dtype=np.int32)
    for img_id, grp in df.groupby("ImageNumber", sort=False):
        idxs = grp.index.to_numpy(dtype=np.int32)
        pts = coords_all[idxs]
        n_core = len(idxs)
        if n_core == 0:
            continue
        tree = cKDTree(pts)
        q_k = min(k_nn, n_core)
        _, nbr_local = tree.query(pts, k=q_k)
        if q_k == 1:
            nbr_local = nbr_local[:, None]
        if q_k < k_nn:
            pad = np.repeat(nbr_local[:, -1:], k_nn - q_k, axis=1)
            nbr_local = np.concatenate([nbr_local, pad], axis=1)
        global_knn[idxs] = idxs[nbr_local]

    # Step 4b: Sample up to max_cells_per_patient anchor cells per patient
    anchor_global_list = []
    for pidx in range(len(valid_pids)):
        p_cells = np.where(patient_idx_all == pidx)[0]
        if len(p_cells) == 0:
            continue
        if len(p_cells) > args.max_cells_per_patient:
            chosen = rng.choice(p_cells, size=args.max_cells_per_patient, replace=False)
            chosen.sort()
        else:
            chosen = p_cells
        anchor_global_list.append(chosen)
    anchor_global = np.concatenate(anchor_global_list).astype(np.int32)

    # Step 4c: Compact cell storage to union of anchors + their K-1 spatial neighbors
    used_global = np.unique(global_knn[anchor_global].reshape(-1))
    remap = np.full(len(df), -1, dtype=np.int32)
    remap[used_global] = np.arange(len(used_global), dtype=np.int32)

    X_kept = X_all[used_global]
    coords_kept = coords_all[used_global]
    anchor_knn = remap[global_knn[anchor_global]]  # [N_anchors, K] into X_kept!
    anchor_patient_idx = patient_idx_all[anchor_global]
    anchor_image_id = img_ids_all[anchor_global]
    anchor_pheno_id = pheno_id_all[anchor_global]

    # Also compute exact full-tissue patient-level raw summary features (for strong non-DL baselines!)
    # (1) Mean + Std of all 36 markers across ALL cells of each patient, (2) 32-class cellPhenotype fractions
    print("[5/5] Computing full-tissue raw expression & phenotype-proportion baselines + saving...", flush=True)
    n_pat = len(valid_pids)
    n_m = len(canon_markers)
    n_ph = len(pheno_cats)
    pat_raw_mean = np.zeros((n_pat, n_m), dtype=np.float32)
    pat_raw_std = np.zeros((n_pat, n_m), dtype=np.float32)
    pat_raw_q75 = np.zeros((n_pat, n_m), dtype=np.float32)
    pat_pheno_frac = np.zeros((n_pat, n_ph), dtype=np.float32)
    pat_n_cells = np.zeros((n_pat,), dtype=np.int32)

    X_f32 = X_all.astype(np.float32)
    for pidx in range(n_pat):
        m_p = patient_idx_all == pidx
        xp = X_f32[m_p]
        pat_n_cells[pidx] = len(xp)
        if len(xp) > 0:
            pat_raw_mean[pidx] = xp.mean(axis=0)
            pat_raw_std[pidx] = xp.std(axis=0)
            pat_raw_q75[pidx] = np.percentile(xp, 75, axis=0)
            ph_p = pheno_id_all[m_p]
            valid_ph = ph_p[ph_p >= 0]
            if len(valid_ph) > 0:
                counts = np.bincount(valid_ph, minlength=n_ph).astype(np.float32)
                pat_pheno_frac[pidx] = counts / counts.sum()

    clin["n_total_cells"] = pat_n_cells
    clin.to_csv(out_dir / "metabric_clinical_patients.csv", index=False)

    npz_path = out_dir / "metabric_clinical_niches.npz"
    np.savez(
        npz_path,
        X=X_kept,
        coords=coords_kept,
        anchor_knn=anchor_knn,
        anchor_patient_idx=anchor_patient_idx,
        anchor_image_id=anchor_image_id,
        anchor_pheno_id=anchor_pheno_id,
        markers=np.asarray(canon_markers),
        phenotypes=np.asarray(pheno_cats),
        pat_raw_mean=pat_raw_mean,
        pat_raw_std=pat_raw_std,
        pat_raw_q75=pat_raw_q75,
        pat_pheno_frac=pat_pheno_frac,
    )

    summary = {
        "n_patients": n_pat,
        "n_total_raw_cells": int(len(df)),
        "n_anchors": int(len(anchor_global)),
        "n_kept_cells": int(len(used_global)),
        "n_canonical_markers": n_m,
        "markers": canon_markers,
        "esm2_matched": len(matched_esm2),
        "esm2_missing": missing_esm2,
        "n_phenotypes": n_ph,
        "os_valid": int((clin["os_event"] >= 0).sum()),
        "os_events": int((clin["os_event"] == 1).sum()),
        "rfs_valid": int((clin["rfs_event"] >= 0).sum()),
        "rfs_events": int((clin["rfs_event"] == 1).sum()),
        "er_valid": int((clin["er_pos"] >= 0).sum()),
        "pr_valid": int((clin["pr_pos"] >= 0).sum()),
        "her2_valid": int((clin["her2_pos"] >= 0).sum()),
        "grade_valid": int((clin["grade_high"] >= 0).sum()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    with (out_dir / "metabric_prep_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nDONE in {summary['elapsed_sec']}s! Saved {npz_path} ({npz_path.stat().st_size / 1e6:.1f} MB)\n"
        f"  Patients: {n_pat} | Anchors: {len(anchor_global):,} | Kept cells: {len(used_global):,} | Markers: {n_m} ({len(matched_esm2)}/{n_m} ESM-2)",
        flush=True,
    )


if __name__ == "__main__":
    main()
