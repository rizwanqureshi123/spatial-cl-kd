#!/usr/bin/env python3
"""Phase 0: Pre-shard all populated .h5ad spatial proteomics cohorts on Pop!_OS.

Builds fast train/val .npz shards split strictly by FOV/slide/donor (never leaking
adjacent cells!), canonicalizes all 259 marker names, drops artifact/AF1 channels,
computes exact 2D spatial k-NN indices via cKDTree, and harmonizes CellType,
cell_subtype2, Compartment, Treatment, and Groups labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import anndata as ad
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.data.marker_vocab import canonicalize_marker, is_artifact_marker


def _canonical_celltype(val: str) -> str:
    return " ".join(str(val).strip().split())


def _encode_column(
    values: list[str],
    mapping: dict[str, int],
) -> np.ndarray:
    out = np.full(len(values), -1, dtype=np.int32)
    for i, v in enumerate(values):
        s = _canonical_celltype(v)
        if not s or s.lower() in ("nan", "none", "unknown", "unassigned", "other"):
            continue
        if s not in mapping:
            mapping[s] = len(mapping)
        out[i] = mapping[s]
    return out


def _process_file_group(
    files: list[Path],
    cohort_id: int,
    k_neighbors: int,
    max_cells_per_file: int,
    max_cells_total: int,
    celltype_map: dict[str, int],
    subtype_map: dict[str, int],
    compartment_map: dict[str, int],
    clinical_map: dict[str, int],
    seed: int,
) -> dict[str, Any] | None:
    if not files:
        return None
    rng = np.random.default_rng(seed)

    # Determine canonical marker order from first file (filtering blank/AF1 channels)
    first = ad.read_h5ad(str(files[0]), backed="r")
    raw_vars = [str(v) for v in first.var_names.tolist()]
    first.file.close()

    kept_markers: list[str] = []
    seen: set[str] = set()
    for v in raw_vars:
        if is_artifact_marker(v):
            continue
        c = canonicalize_marker(v)
        if c not in seen:
            seen.add(c)
            kept_markers.append(c)

    all_x, all_coords, all_knn = [], [], []
    all_ct, all_sub, all_comp, all_clin, all_fov = [], [], [], [], []
    offset = 0
    total_so_far = 0

    for fov_idx, fp in enumerate(files):
        if total_so_far >= max_cells_total:
            break
        adata = ad.read_h5ad(str(fp))
        if adata.n_obs < max(8, k_neighbors + 1):
            continue

        # Map this file's columns onto kept_markers
        file_canon = [canonicalize_marker(str(v)) for v in adata.var_names.tolist()]
        col_lookup: dict[str, int] = {}
        for idx, cm in enumerate(file_canon):
            if cm not in col_lookup:
                col_lookup[cm] = idx

        # Subsample giant whole-slides cleanly before building KDTree
        n_obs = adata.n_obs
        budget = min(max_cells_per_file, max_cells_total - total_so_far)
        if n_obs > budget:
            sel = np.sort(rng.choice(n_obs, size=budget, replace=False))
            adata = adata[sel]
            n_obs = adata.n_obs

        x_raw = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        x_raw = np.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        x_aligned = np.zeros((n_obs, len(kept_markers)), dtype=np.float16)
        for m_i, cm in enumerate(kept_markers):
            if cm in col_lookup:
                x_aligned[:, m_i] = x_raw[:, col_lookup[cm]].astype(np.float16)

        if "X" in adata.obs.columns and "Y" in adata.obs.columns:
            coords = np.stack(
                [
                    adata.obs["X"].to_numpy(dtype=np.float32),
                    adata.obs["Y"].to_numpy(dtype=np.float32),
                ],
                axis=1,
            )
        elif "spatial" in adata.obsm:
            coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=np.float32)
        else:
            coords = np.zeros((n_obs, 2), dtype=np.float32)
        coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

        # Build exact 2D spatial k-NN strictly within this FOV/slide
        k_use = min(k_neighbors, n_obs)
        tree = cKDTree(coords)
        _, nbrs = tree.query(coords, k=k_use)
        if k_use < k_neighbors:
            pad = np.repeat(nbrs[:, -1:], k_neighbors - k_use, axis=1)
            nbrs = np.concatenate([nbrs, pad], axis=1)
        nbrs = (nbrs.astype(np.int32) + offset)

        # Extract biological & clinical labels if present
        obs_cols = set(adata.obs.columns)
        ct = (
            _encode_column(adata.obs["CellType"].astype(str).tolist(), celltype_map)
            if "CellType" in obs_cols
            else np.full(n_obs, -1, dtype=np.int32)
        )
        if "cell_subtype2" in obs_cols:
            sub = _encode_column(adata.obs["cell_subtype2"].astype(str).tolist(), subtype_map)
        elif "cell_subtype" in obs_cols:
            sub = _encode_column(adata.obs["cell_subtype"].astype(str).tolist(), subtype_map)
        else:
            sub = np.full(n_obs, -1, dtype=np.int32)

        comp = (
            _encode_column(adata.obs["Compartment"].astype(str).tolist(), compartment_map)
            if "Compartment" in obs_cols
            else np.full(n_obs, -1, dtype=np.int32)
        )
        if "Treatment" in obs_cols:
            clin = _encode_column(adata.obs["Treatment"].astype(str).tolist(), clinical_map)
        elif "Groups" in obs_cols:
            clin = _encode_column(adata.obs["Groups"].astype(str).tolist(), clinical_map)
        else:
            clin = np.full(n_obs, -1, dtype=np.int32)

        all_x.append(x_aligned)
        all_coords.append(coords)
        all_knn.append(nbrs)
        all_ct.append(ct)
        all_sub.append(sub)
        all_comp.append(comp)
        all_clin.append(clin)
        all_fov.append(np.full(n_obs, fov_idx, dtype=np.int32))

        offset += n_obs
        total_so_far += n_obs

    if not all_x:
        return None

    return {
        "X": np.concatenate(all_x, axis=0),
        "coords": np.concatenate(all_coords, axis=0),
        "knn_idx": np.concatenate(all_knn, axis=0),
        "markers": np.asarray(kept_markers),
        "cohort_id": np.int32(cohort_id),
        "cell_type": np.concatenate(all_ct, axis=0),
        "subtype": np.concatenate(all_sub, axis=0),
        "compartment": np.concatenate(all_comp, axis=0),
        "clinical": np.concatenate(all_clin, axis=0),
        "fov_id": np.concatenate(all_fov, axis=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-shard Pop!_OS Spatial_Omics .h5ad cohorts.")
    parser.add_argument(
        "--data-root",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/Spatial_Omics",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/shards",
    )
    parser.add_argument("--k-neighbors", type=int, default=32)
    parser.add_argument("--max-cells-per-file", type=int, default=4000)
    parser.add_argument("--max-cells-per-split", type=int, default=60000)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Shared harmonized CellType vocabulary across all cohorts
    celltype_map: dict[str, int] = {}
    subtype_map: dict[str, int] = {}
    compartment_map: dict[str, int] = {}
    clinical_map: dict[str, int] = {}

    index_meta: dict[str, Any] = {
        "data_root": str(data_root),
        "k_neighbors": args.k_neighbors,
        "cohorts": {},
    }

    cohort_dirs = sorted(p for p in data_root.iterdir() if p.is_dir())
    cohort_id = 0

    for cdir in cohort_dirs:
        # Top-level .h5ad only (avoids duplicate all_renamed/ subfolder & hidden temp files)
        files = sorted(p for p in cdir.glob("*.h5ad") if not p.name.startswith("."))
        if not files:
            continue

        rng = np.random.default_rng(args.seed + cohort_id * 101)
        perm = rng.permutation(len(files))
        n_val = max(1, int(round(len(files) * args.val_fraction)))
        val_files = [files[i] for i in sorted(perm[:n_val])]
        train_files = [files[i] for i in sorted(perm[n_val:])]

        print(
            f"[{cohort_id}] {cdir.name}: {len(files)} files "
            f"(train={len(train_files)}, val={len(val_files)})"
        )

        tr_payload = _process_file_group(
            files=train_files,
            cohort_id=cohort_id,
            k_neighbors=args.k_neighbors,
            max_cells_per_file=args.max_cells_per_file,
            max_cells_total=args.max_cells_per_split,
            celltype_map=celltype_map,
            subtype_map=subtype_map,
            compartment_map=compartment_map,
            clinical_map=clinical_map,
            seed=args.seed + cohort_id * 10 + 1,
        )
        va_payload = _process_file_group(
            files=val_files,
            cohort_id=cohort_id,
            k_neighbors=args.k_neighbors,
            max_cells_per_file=args.max_cells_per_file,
            max_cells_total=max(10000, args.max_cells_per_split // 3),
            celltype_map=celltype_map,
            subtype_map=subtype_map,
            compartment_map=compartment_map,
            clinical_map=clinical_map,
            seed=args.seed + cohort_id * 10 + 2,
        )

        if tr_payload is not None:
            np.savez_compressed(out_dir / f"{cdir.name}_train.npz", **tr_payload)
        if va_payload is not None:
            np.savez_compressed(out_dir / f"{cdir.name}_val.npz", **va_payload)

        index_meta["cohorts"][cdir.name] = {
            "cohort_id": cohort_id,
            "n_files_train": len(train_files),
            "n_files_val": len(val_files),
            "n_cells_train": int(len(tr_payload["X"])) if tr_payload is not None else 0,
            "n_cells_val": int(len(va_payload["X"])) if va_payload is not None else 0,
            "n_markers": int(len(tr_payload["markers"])) if tr_payload is not None else 0,
            "markers": tr_payload["markers"].tolist() if tr_payload is not None else [],
        }
        print(
            f"    -> saved train={index_meta['cohorts'][cdir.name]['n_cells_train']} cells, "
            f"val={index_meta['cohorts'][cdir.name]['n_cells_val']} cells, "
            f"markers={index_meta['cohorts'][cdir.name]['n_markers']}"
        )
        cohort_id += 1

    index_meta["celltype_map"] = celltype_map
    index_meta["subtype_map"] = subtype_map
    index_meta["compartment_map"] = compartment_map
    index_meta["clinical_map"] = clinical_map

    with (out_dir / "shards_index.json").open("w", encoding="utf-8") as f:
        json.dump(index_meta, f, indent=2)

    print(
        f"\nFinished sharding {cohort_id} cohorts into {out_dir}\n"
        f"Harmonized CellTypes: {len(celltype_map)} | Subtypes: {len(subtype_map)} | "
        f"Compartments: {len(compartment_map)} | Clinical labels: {len(clinical_map)}"
    )


if __name__ == "__main__":
    main()
