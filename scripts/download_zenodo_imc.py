#!/usr/bin/env python3
"""Download, verify, extract, and inspect public Zenodo IMC datasets for SpatialCL-KD.

Examples:
  # List all 9 public Zenodo IMC datasets (starter pack + extended)
  python scripts/download_zenodo_imc.py --list

  # Dry-run Zenodo API lookup for the 4-cohort starter pack (~3.8 GB total)
  python scripts/download_zenodo_imc.py --dry-run

  # Download, extract, and inspect starter pack with ESM-2 marker coverage check
  python scripts/download_zenodo_imc.py \
    --out-dir /path/to/data/zenodo_imc \
    --esm2-path /path/to/cache/esm2_real_640d.npz

  # Re-run panel/mask/ESM-2 inspection only on already-downloaded cohorts
  python scripts/download_zenodo_imc.py \
    --out-dir /path/to/data/zenodo_imc \
    --esm2-path /path/to/cache/esm2_real_640d.npz \
    --inspect-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.imaging.zenodo_imc import (
    STARTER_PACK_KEYS,
    ZENODO_IMC_CATALOG,
    build_standard_cohort_manifest,
    download_file_resumable,
    fetch_zenodo_record_files,
    safe_extract_zip,
    select_record_files,
)


def print_catalog() -> None:
    print(f"{'Key':<18} {'Tier':<13} {'Imgs':>5} {'~GB':>5}  {'Record':<10} Study & Tissue")
    print("-" * 108)
    for key, s in ZENODO_IMC_CATALOG.items():
        print(
            f"{key:<18} {s.priority_tier:<13} {s.num_images:>5} {s.approx_gb:>5.1f}  "
            f"{s.record_id:<10} {s.study} — {s.cancer_tissue}"
        )
    starter_gb = sum(ZENODO_IMC_CATALOG[k].approx_gb for k in STARTER_PACK_KEYS)
    print("-" * 108)
    print(f"Default starter pack ({len(STARTER_PACK_KEYS)} studies, ~{starter_gb:.1f} GB): {', '.join(STARTER_PACK_KEYS)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and inspect public CC-BY Zenodo IMC datasets for SpatialCL-KD."
    )
    parser.add_argument("--list", action="store_true", help="Print available Zenodo IMC datasets and exit.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(STARTER_PACK_KEYS),
        help="Dataset keys to process (default: 4-cohort starter pack). Use 'all' for all 9.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "data" / "zenodo_imc"),
        help="Root output directory for downloaded archives and extracted cohorts.",
    )
    parser.add_argument(
        "--esm2-path",
        type=str,
        default=None,
        help="Optional path to esm2_real_640d.npz to check canonical marker coverage.",
    )
    parser.add_argument(
        "--all-record-files",
        action="store_true",
        help="Download every file in each Zenodo deposit instead of preferred image/mask/metadata files.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Query Zenodo API and print planned downloads only.")
    parser.add_argument("--inspect-only", action="store_true", help="Skip downloading; inspect existing folders.")
    parser.add_argument("--no-extract", action="store_true", help="Download archives without extracting .zip files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list:
        print_catalog()
        return 0

    keys = list(ZENODO_IMC_CATALOG.keys()) if "all" in args.datasets else args.datasets
    unknown = [k for k in keys if k not in ZENODO_IMC_CATALOG]
    if unknown:
        print(f"ERROR: Unknown dataset key(s): {unknown}. Run with --list to see valid keys.", file=sys.stderr)
        return 1

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    esm2_path = Path(args.esm2_path) if args.esm2_path else None

    summary: dict[str, Any] = {"out_dir": str(out_root.resolve()), "cohorts": {}}

    for key in keys:
        study = ZENODO_IMC_CATALOG[key]
        cohort_dir = out_root / key
        archives_dir = cohort_dir / "_archives"
        print(f"\n=== [{key}] {study.study} (Zenodo {study.record_id}) ===", flush=True)
        print(f"    Tissue: {study.cancer_tissue} | {study.notes}", flush=True)

        if not args.inspect_only:
            files = fetch_zenodo_record_files(study.record_id)
            selected = select_record_files(files, study, download_all_files=args.all_record_files)
            total_mb = sum(f["size"] for f in selected) / 1e6
            print(f"    Selected {len(selected)}/{len(files)} file(s) ({total_mb:.1f} MB):", flush=True)
            for f in selected:
                print(f"      - {f['key']} ({f['size'] / 1e6:.1f} MB) md5={f['md5']}", flush=True)

            if args.dry_run:
                summary["cohorts"][key] = {"record_id": study.record_id, "planned_files": selected}
                continue

            for f in selected:
                dest = archives_dir / f["key"] if f["key"].lower().endswith(".zip") else cohort_dir / f["key"]
                download_file_resumable(
                    url=f["download_url"],
                    dest_path=dest,
                    expected_size=f["size"] or None,
                    expected_md5=f["md5"],
                )
                if dest.suffix.lower() == ".zip" and not args.no_extract:
                    marker_file = cohort_dir / f".extracted_{dest.stem}"
                    if not marker_file.exists():
                        print(f"  [extract] {dest.name} -> {cohort_dir}", flush=True)
                        safe_extract_zip(dest, cohort_dir)
                        marker_file.write_text("ok\n", encoding="utf-8")
                    else:
                        print(f"  [skip extract] {dest.name} already extracted.", flush=True)

        if not args.dry_run and cohort_dir.exists():
            manifest = build_standard_cohort_manifest(
                cohort_dir=cohort_dir,
                study_key=key,
                esm2_cache_path=esm2_path,
                write_json=True,
            )
            p_rep = manifest.get("panel_esm2_report")
            esm_str = (
                f"{p_rep['num_in_esm2_cache']}/{p_rep['num_raw_channels']} in ESM-2 cache "
                f"(missing={p_rep['missing_from_esm2'][:8]})"
                if p_rep
                else "no panel CSV auto-detected yet"
            )
            print(
                f"  [inspect] ROIs={manifest['num_rois']}, paired_masks={manifest['num_paired_masks']}, "
                f"tables={len(manifest['metadata_tables'])}, panel={manifest['panel_file']} ({esm_str})",
                flush=True,
            )
            summary["cohorts"][key] = {
                "manifest_path": str((cohort_dir / "cohort_manifest.json").resolve()),
                "num_rois": manifest["num_rois"],
                "num_paired_masks": manifest["num_paired_masks"],
                "panel_file": manifest["panel_file"],
                "panel_esm2_report": p_rep,
                "metadata_tables": manifest["metadata_tables"],
                "h5ad_files": manifest["h5ad_files"],
            }

    if not args.dry_run:
        summary_path = out_root / "zenodo_inspection_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved inspection summary to {summary_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
