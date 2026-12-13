#!/usr/bin/env python3
"""Scan a Pop!_OS directory of spatial biology datasets and draft datasets_manifest.json."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any

# Allow running directly without pip install -e .
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.data.marker_vocab import canonicalize_marker


def _try_read_marker_file(folder: Path) -> list[str]:
    for cand in ["markers.csv", "panel.csv", "channels.csv", "markers.txt", "channels.txt"]:
        fp = folder / cand
        if not fp.exists():
            continue
        if fp.suffix == ".txt":
            return [line.strip() for line in fp.read_text(encoding="utf-8").splitlines() if line.strip()]
        with fp.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                col = next(
                    (
                        c
                        for c in reader.fieldnames
                        if any(k in c.lower() for k in ("marker", "channel", "target", "gene", "name", "protein"))
                    ),
                    reader.fieldnames[0],
                )
                return [row[col].strip() for row in reader if row.get(col, "").strip()]
    return []


def _try_read_h5ad_markers(h5ad_path: Path) -> list[str]:
    try:
        import anndata as ad

        adata = ad.read_h5ad(str(h5ad_path), backed="r")
        markers = [str(v) for v in adata.var_names.tolist()]
        adata.file.close()
        return markers
    except Exception:
        return []


def _detect_dataset_entry(item: Path) -> dict[str, Any] | None:
    if item.is_file():
        if item.suffix == ".h5ad":
            return {
                "name": item.stem,
                "platform": "UNKNOWN",
                "format": "h5ad",
                "path": str(item.resolve()),
                "markers": [canonicalize_marker(m) for m in _try_read_h5ad_markers(item)],
            }
        if item.suffix in (".tif", ".tiff"):
            return {
                "name": item.stem,
                "platform": "UNKNOWN",
                "format": "ometiff",
                "path": str(item.resolve()),
                "markers": [],
            }
        return None

    if item.is_dir():
        if item.suffix == ".zarr" or (item / ".zarray").exists() or (item / ".zgroup").exists():
            return {
                "name": item.stem,
                "platform": "UNKNOWN",
                "format": "zarr",
                "path": str(item.resolve()),
                "markers": [canonicalize_marker(m) for m in _try_read_marker_file(item)],
            }
        npz_files = list(item.glob("*.npz"))
        tif_files = list(item.glob("*.tif")) + list(item.glob("*.tiff"))
        h5ad_files = list(item.glob("*.h5ad"))

        markers = [canonicalize_marker(m) for m in _try_read_marker_file(item)]
        if npz_files:
            return {
                "name": item.name,
                "platform": "UNKNOWN",
                "format": "npz_patches",
                "path": str(item.resolve()),
                "file_count": len(npz_files),
                "markers": markers,
            }
        if tif_files:
            return {
                "name": item.name,
                "platform": "UNKNOWN",
                "format": "ometiff",
                "path": str(item.resolve()),
                "file_count": len(tif_files),
                "markers": markers,
            }
        if h5ad_files:
            if not markers:
                markers = [canonicalize_marker(m) for m in _try_read_h5ad_markers(h5ad_files[0])]
            return {
                "name": item.name,
                "platform": "UNKNOWN",
                "format": "h5ad",
                "path": str(h5ad_files[0].resolve()),
                "file_count": len(h5ad_files),
                "markers": markers,
            }
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect local spatial biology datasets and generate datasets_manifest.json."
    )
    parser.add_argument("--data-root", type=str, required=True, help="Root folder containing your ~11 datasets.")
    parser.add_argument(
        "--output",
        type=str,
        default="configs/datasets_manifest.json",
        help="Path to write the generated manifest JSON.",
    )
    parser.add_argument("--ldo-count", type=int, default=2, help="Number of cohorts to hold out for LDO testing.")
    args = parser.parse_args()

    root = Path(args.data_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    entries: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if child.name.startswith("."):
            continue
        detected = _detect_dataset_entry(child)
        if detected is not None:
            entries.append(detected)

    # Assign splits: hold out last `ldo_count` cohorts for unseen-dataset benchmarking
    n = len(entries)
    for idx, entry in enumerate(entries):
        if n >= args.ldo_count + 2 and idx >= n - args.ldo_count:
            entry["split"] = "test_ldo"
        elif n >= args.ldo_count + 3 and idx == n - args.ldo_count - 1:
            entry["split"] = "val_id"
        else:
            entry["split"] = "train"

    manifest = {
        "esm2_embeddings_path": "artifacts/esm2_marker_embeddings.npz",
        "patch_size": 64,
        "stride": 64,
        "normalization": "arcsinh_zscore",
        "arcsinh_cofactor": 5.0,
        "datasets": entries,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    marker_counter: Counter[str] = Counter()
    for e in entries:
        marker_counter.update(set(e.get("markers", [])))

    print(f"Discovered {len(entries)} datasets under {root}")
    for e in entries:
        print(
            f"  - {e['name']:<32} fmt={e['format']:<11} split={e['split']:<8} markers={len(e['markers'])}"
        )
    if marker_counter:
        top = ", ".join(f"{m}({c})" for m, c in marker_counter.most_common(15))
        print(f"\nUnique canonical markers: {len(marker_counter)}")
        print(f"Most shared markers across cohorts: {top}")
    print(f"\nWrote manifest draft to: {out_path}")


if __name__ == "__main__":
    main()
