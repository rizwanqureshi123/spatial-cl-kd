#!/usr/bin/env python3
"""Prepare Sorin et al. (Nature 2023) 416-Patient LUAD IMC Cohort for Single-Cell Spatial Clinical Evaluation.

Extracts exact single-cell protein expression + (x, y) spatial centroids from ALL 416 LUAD patient IMC cores
using the published cell segmentation masks (`nucleiOccupancyIndexed` in `nuclei_multiscale.mat`) and
16-class expert cell-type annotations (`LUAD_IMC_CellType/*.mat`), joined cleanly to `LUAD Clinical Data.xlsx`.

100% CPU (~60-90 seconds across all 416 patients). Saves:
  - sorin_luad_clinical_niches.npz  (compact float16 expression, coords, core-local 24-NN, patient_idx, cell_type)
  - sorin_luad_patients.csv         (416-patient clinical table: OS years/event, Progression, Stage, Histology, Age, Sex, Smoking)
  - sorin_prep_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.spatial import cKDTree
import tifffile

# 15 canonical biological markers in Sorin LUAD 18-ch IMC stack (100% present in esm2_real_640d.npz)
# Raw stack: 0:TTF1, 1:PANCK, 2:CD68, 3:CD3, 4:CD4, 5:FOXP3, 6:CD8A, 7:CD163, 8:CD20, 9:MPO,
#            10:CD16, 11:CD14, 12:CD31, 13:CD117, 14:CD94, 15:HLADR, 16:CD11C, 17:DNA1
SORIN_MARKERS: list[str] = [
    "PANCK", "CD68", "CD3", "CD4", "FOXP3", "CD8A", "CD163", "CD20",
    "MPO", "CD16", "CD14", "CD31", "CD117", "HLADR", "CD11C",
]
SORIN_CH_IDX: list[int] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16]


def read_xlsx_sheet(path: Path, sheet_index: int = 0) -> list[list[str]]:
    """Dependency-free sparse-safe .xlsx reader using exact Excel column letters (A, B, ..., AA)."""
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


def extract_mat_cell_labels(mat_path: Path) -> list[str]:
    mat = sio.loadmat(mat_path)
    raw = mat["cellTypes"].reshape(-1)
    labels: list[str] = []
    for item in raw:
        while isinstance(item, np.ndarray) and item.size > 0:
            item = item.flat[0]
        labels.append(str(item).strip())
    return labels


def extract_cells_from_core(img_chw: np.ndarray, seg_hw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized per-cell mean expression [N_cells, C] and (x, y) centroids [N_cells, 2] from mask."""
    C, H, W = img_chw.shape
    sh, sw = seg_hw.shape
    h = min(H, sh)
    w = min(W, sw)
    img = img_chw[:, :h, :w].astype(np.float32)
    seg = seg_hw[:h, :w].astype(np.int32)

    flat_seg = seg.reshape(-1)
    max_id = int(flat_seg.max())
    if max_id < 1:
        return np.empty((0,), dtype=np.int32), np.empty((0, C), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    counts = np.bincount(flat_seg, minlength=max_id + 1)
    valid_ids = np.where(counts[1:] > 0)[0] + 1
    if len(valid_ids) == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0, C), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    # Vectorized (x, y) centroids
    yy, xx = np.indices((h, w), dtype=np.float32)
    cx = np.bincount(flat_seg, weights=xx.reshape(-1), minlength=max_id + 1)[valid_ids] / counts[valid_ids]
    cy = np.bincount(flat_seg, weights=yy.reshape(-1), minlength=max_id + 1)[valid_ids] / counts[valid_ids]
    coords = np.stack([cx, cy], axis=1).astype(np.float32)

    # Vectorized per-channel mean intensity
    expr = np.zeros((len(valid_ids), C), dtype=np.float32)
    for c in range(C):
        sums = np.bincount(flat_seg, weights=img[c].reshape(-1), minlength=max_id + 1)[valid_ids]
        expr[:, c] = sums / counts[valid_ids]

    return valid_ids.astype(np.int32), expr, coords


def parse_float(val: str) -> float:
    s = str(val).strip()
    if s in ("", "NA", "NaN", "nan", "None"):
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_int_flag(val: str) -> int:
    f = parse_float(val)
    return -1 if not np.isfinite(f) else int(round(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Sorin 2023 LUAD 416-patient single-cell spatial cohort.")
    parser.add_argument(
        "--sorin-root",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/zenodo_imc/sorin_2023/LungData",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/clinical_imc/sorin_luad_prepared",
    )
    parser.add_argument("--k-neighbors", type=int, default=24)
    parser.add_argument("--max-cells-per-patient", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    sroot = Path(args.sorin_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Parsing LUAD Clinical Data.xlsx (sparse-safe)...", flush=True)
    rows = read_xlsx_sheet(sroot / "LUAD Clinical Data.xlsx", sheet_index=0)
    hdr = rows[0]
    clin_records = []
    for row in rows[1:]:
        if not row or not row[0].strip():
            continue
        rec = {hdr[i]: (row[i] if i < len(row) else "") for i in range(len(hdr))}
        key = row[0].strip()
        # Strip trailing A/B on paired cores so patient_id groups paired cores together
        pat_id = re.sub(r"[AB]$", "", key) if "_V" in key else key
        clin_records.append(
            {
                "core_key": key,
                "patient_id": pat_id,
                "sex_female": parse_int_flag(rec.get(next(c for c in hdr if "Sex" in c), "")),
                "age_ge75": parse_int_flag(rec.get(next(c for c in hdr if "Age" in c), "")),
                "smoking_nonsmoker": parse_int_flag(rec.get(next(c for c in hdr if "Smoking" in c), "")),
                "stage_high": parse_int_flag(rec.get(next(c for c in hdr if "Stage" in c), "")),
                "progression": parse_int_flag(rec.get(next(c for c in hdr if "Progression" in c), "")),
                "os_event": parse_int_flag(rec.get(next(c for c in hdr if "Death" in c), "")),
                "os_years": parse_float(rec.get(next(c for c in hdr if "Survival" in c), "")),
                "histology_cls": parse_int_flag(rec.get(next(c for c in hdr if "histological" in c.lower()), "")),
            }
        )
    clin_core_df = pd.DataFrame(clin_records)
    # High-grade WHO LUAD architecture: Micropapillary (4) or Solid (5) vs Lepidic(1)/Papillary(2)/Acinar(3)
    clin_core_df["high_grade_hist"] = np.where(
        clin_core_df["histology_cls"] <= 0, -1, (clin_core_df["histology_cls"] >= 4).astype(np.int32)
    )
    print(
        f"      Parsed {len(clin_core_df)} clinical cores across {clin_core_df['patient_id'].nunique()} unique patients "
        f"(OS valid={(clin_core_df['os_event']>=0).sum()}, deaths={(clin_core_df['os_event']==1).sum()}, "
        f"prog={(clin_core_df['progression']==1).sum()}, hist={(clin_core_df['histology_cls']>0).sum()}).",
        flush=True,
    )

    print("[2/4] Extracting single-cell expression & spatial centroids from IMC masks on CPU...", flush=True)
    tif_map = {p.stem: p for p in sorted((sroot / "LUAD_IMC_MaskTif").glob("*.tif*"))}
    core_rows = []
    all_X, all_coords, all_pat_ids, all_core_ids, all_ct_strs = [], [], [], [], []
    ct_vocab_set: set[str] = set()

    matched_cores = [r for r in clin_core_df.to_dict("records") if r["core_key"] in tif_map]
    print(f"      Found {len(matched_cores)} matched IMC cores with .tiff stacks.", flush=True)

    for idx, rec in enumerate(matched_cores):
        stem = rec["core_key"]
        tif_p = tif_map[stem]
        seg_p = sroot / "LUAD_IMC_Segmentation" / stem / "nuclei_multiscale.mat"
        ct_p = sroot / "LUAD_IMC_CellType" / f"{stem}.mat"
        if not seg_p.is_file():
            continue
        raw = tifffile.imread(tif_p)
        if raw.ndim != 3 or raw.shape[0] <= max(SORIN_CH_IDX):
            continue
        seg = sio.loadmat(seg_p)["nucleiOccupancyIndexed"]
        cids, expr, coords = extract_cells_from_core(raw[SORIN_CH_IDX], seg)
        if len(cids) < 5:
            continue

        ct_strs = ["UNKNOWN"] * len(cids)
        if ct_p.is_file():
            labels_all = extract_mat_cell_labels(ct_p)
            for i, cid in enumerate(cids):
                if 1 <= cid <= len(labels_all) and labels_all[cid - 1] != "NONE":
                    lbl = labels_all[cid - 1]
                    ct_strs[i] = lbl
                    ct_vocab_set.add(lbl)

        core_rows.append(rec)
        all_X.append(expr)
        all_coords.append(coords)
        all_pat_ids.append(np.full(len(cids), rec["patient_id"], dtype=object))
        all_core_ids.append(np.full(len(cids), len(core_rows) - 1, dtype=np.int32))
        all_ct_strs.extend(ct_strs)

        if (idx + 1) % 80 == 0 or (idx + 1) == len(matched_cores):
            print(f"      Processed {idx + 1}/{len(matched_cores)} cores ({sum(len(x) for x in all_X):,} cells)...", flush=True)

    # Deduplicate to patient-level clinical table
    pat_df = pd.DataFrame(core_rows).drop_duplicates(subset=["patient_id"]).reset_index(drop=True)
    pat_df["patient_idx"] = np.arange(len(pat_df), dtype=np.int32)
    pid_to_idx = dict(zip(pat_df["patient_id"], pat_df["patient_idx"]))

    X_raw = np.concatenate(all_X, axis=0).astype(np.float32)
    coords_all = np.concatenate(all_coords, axis=0).astype(np.float32)
    core_id_all = np.concatenate(all_core_ids, axis=0).astype(np.int32)
    pat_str_all = np.concatenate(all_pat_ids, axis=0)
    pat_idx_all = np.asarray([pid_to_idx[p] for p in pat_str_all], dtype=np.int32)

    ct_cats = sorted(ct_vocab_set)
    ct_to_id = {c: i for i, c in enumerate(ct_cats)}
    ct_id_all = np.asarray([ct_to_id.get(s, -1) for s in all_ct_strs], dtype=np.int32)

    print(f"[3/4] Normalizing {len(X_raw):,} cells (arcsinh + clipped z-score) & building {args.k_neighbors}-NN graphs...", flush=True)
    X_norm = np.arcsinh(np.clip(np.nan_to_num(X_raw, nan=0.0), 0.0, None) / 5.0)
    mu = X_norm.mean(axis=0, keepdims=True)
    sd = X_norm.std(axis=0, keepdims=True) + 1e-6
    X_norm = np.clip((X_norm - mu) / sd, -5.0, 5.0).astype(np.float16)

    k_nn = args.k_neighbors
    global_knn = np.zeros((len(X_norm), k_nn), dtype=np.int32)
    for cid in range(len(core_rows)):
        idxs = np.where(core_id_all == cid)[0]
        if len(idxs) == 0:
            continue
        pts = coords_all[idxs]
        tree = cKDTree(pts)
        q_k = min(k_nn, len(idxs))
        _, nbr = tree.query(pts, k=q_k)
        if q_k == 1:
            nbr = nbr[:, None]
        if q_k < k_nn:
            nbr = np.concatenate([nbr, np.repeat(nbr[:, -1:], k_nn - q_k, axis=1)], axis=1)
        global_knn[idxs] = idxs[nbr]

    rng = np.random.default_rng(args.seed)
    n_pat = len(pat_df)
    anchor_list = []
    for p in range(n_pat):
        p_cells = np.where(pat_idx_all == p)[0]
        if len(p_cells) == 0:
            continue
        if len(p_cells) > args.max_cells_per_patient:
            ch = rng.choice(p_cells, size=args.max_cells_per_patient, replace=False)
            ch.sort()
            anchor_list.append(ch)
        else:
            anchor_list.append(p_cells)
    anchor_global = np.concatenate(anchor_list).astype(np.int32)

    used_global = np.unique(global_knn[anchor_global].reshape(-1))
    remap = np.full(len(X_norm), -1, dtype=np.int32)
    remap[used_global] = np.arange(len(used_global), dtype=np.int32)

    X_kept = X_norm[used_global]
    coords_kept = coords_all[used_global]
    anchor_knn = remap[global_knn[anchor_global]]
    anchor_pat_idx = pat_idx_all[anchor_global]
    anchor_ct_id = ct_id_all[anchor_global]

    print("[4/4] Computing full-tissue raw & expert cell-type proportion baselines + saving...", flush=True)
    n_m = len(SORIN_MARKERS)
    n_ct = len(ct_cats)
    pat_raw_mean = np.zeros((n_pat, n_m), dtype=np.float32)
    pat_raw_std = np.zeros((n_pat, n_m), dtype=np.float32)
    pat_raw_q75 = np.zeros((n_pat, n_m), dtype=np.float32)
    pat_ct_frac = np.zeros((n_pat, max(1, n_ct)), dtype=np.float32)
    pat_n_cells = np.zeros((n_pat,), dtype=np.int32)

    X_f32 = X_norm.astype(np.float32)
    for p in range(n_pat):
        mp = pat_idx_all == p
        xp = X_f32[mp]
        pat_n_cells[p] = len(xp)
        if len(xp) > 0:
            pat_raw_mean[p] = xp.mean(axis=0)
            pat_raw_std[p] = xp.std(axis=0)
            pat_raw_q75[p] = np.percentile(xp, 75, axis=0)
            ctp = ct_id_all[mp]
            v = ctp[ctp >= 0]
            if len(v) > 0 and n_ct > 0:
                cnt = np.bincount(v, minlength=n_ct).astype(np.float32)
                pat_ct_frac[p] = cnt / cnt.sum()

    pat_df["n_total_cells"] = pat_n_cells
    pat_df.to_csv(out_dir / "sorin_luad_patients.csv", index=False)

    npz_path = out_dir / "sorin_luad_clinical_niches.npz"
    np.savez(
        npz_path,
        X=X_kept,
        coords=coords_kept,
        anchor_knn=anchor_knn,
        anchor_patient_idx=anchor_pat_idx,
        anchor_ct_id=anchor_ct_id,
        markers=np.asarray(SORIN_MARKERS),
        cell_types=np.asarray(ct_cats),
        pat_raw_mean=pat_raw_mean,
        pat_raw_std=pat_raw_std,
        pat_raw_q75=pat_raw_q75,
        pat_ct_frac=pat_ct_frac,
    )

    summary = {
        "n_patients": n_pat,
        "n_cores": len(core_rows),
        "n_total_cells": int(len(X_raw)),
        "n_anchors": int(len(anchor_global)),
        "n_kept_cells": int(len(used_global)),
        "markers": SORIN_MARKERS,
        "cell_types": ct_cats,
        "os_valid": int(((pat_df["os_event"] >= 0) & pat_df["os_years"].notna()).sum()),
        "os_deaths": int((pat_df["os_event"] == 1).sum()),
        "progression_events": int((pat_df["progression"] == 1).sum()),
        "histology_valid": int((pat_df["histology_cls"] > 0).sum()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    with (out_dir / "sorin_prep_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nDONE in {summary['elapsed_sec']}s! Saved {npz_path} ({npz_path.stat().st_size / 1e6:.1f} MB)\n"
        f"  Patients: {n_pat} | Cores: {len(core_rows)} | Total cells: {len(X_raw):,} | Cell types: {n_ct}",
        flush=True,
    )


if __name__ == "__main__":
    main()
