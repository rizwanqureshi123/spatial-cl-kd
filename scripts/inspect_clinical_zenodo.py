"""Sprint 1B: Inspect & download compact single-cell + clinical metadata files from Zenodo IMC cohorts.

Targets three large-N, open-access, outcomes-linked spatial proteomics cohorts:
  1. Danenberg et al. (Nature Genetics 2022) — METABRIC Breast Cancer IMC (~693 pts, Zenodo 5850952)
  2. Cords et al. (Cancer Cell 2024) — Zurich NSCLC CAF IMC (1,070 pts, Zenodo 7540604)
  3. Jackson et al. (Nature 2020) — Basel Breast Cancer IMC (352 pts, Zenodo 3518284)

By default runs in --inspect mode (lists all files, sizes, MD5s, access status).
With --download, fetches ONLY lightweight processed single-cell / clinical metadata files
(skipping multi-tens-of-GB raw OME-TIFF image archives).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


RECORDS = {
    "danenberg_2022_metabric": {
        "record_id": "5850952",
        "citation": "Danenberg et al., Nature Genetics 2022 (METABRIC Breast IMC, ~693 patients)",
    },
    "cords_2024_nsclc": {
        "record_id": "7540604",
        "citation": "Cords et al., Cancer Cell 2024 (Zurich NSCLC CAF IMC, 1,070 patients)",
    },
    "jackson_2020_basel": {
        "record_id": "3518284",
        "citation": "Jackson et al., Nature 2020 (Basel Breast IMC, 352 patients)",
    },
}

# Skip massive raw image stacks; keep single-cell tables, .rds/.h5ad/.csv, and clinical metadata
SKIP_KEYWORDS = ("ome", "tiff", "mcd", "mask", "histocat", "fullstack", "raw_images", "images.zip")
KEEP_KEYWORDS = ("singlecell", "single_cell", "clinical", "metadata", "sce", ".rds", ".csv", ".tsv", ".xlsx", ".h5ad", "panel", "marker", "patient", "cells")


def fetch_record(record_id: str) -> dict:
    url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "SpatialCL-KD/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def should_download(fname: str, size_bytes: int, max_mb: float) -> bool:
    low = fname.lower()
    if size_bytes > max_mb * 1024 * 1024:
        return False
    if any(k in low for k in SKIP_KEYWORDS) and not any(k in low for k in ("singlecell", "single_cell", "metadata", "clinical")):
        return False
    return any(k in low for k in KEEP_KEYWORDS) or size_bytes < 50 * 1024 * 1024


def download_file(url: str, dest: Path, expected_md5: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_md5:
        h = hashlib.md5()
        with dest.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() == expected_md5:
            print(f"  [CACHED OK] {dest.name} (MD5 verified)", flush=True)
            return
    print(f"  [DOWNLOAD] {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "SpatialCL-KD/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.md5()
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            h.update(chunk)
    tmp.replace(dest)
    got_md5 = h.hexdigest()
    status = "MD5 OK" if (not expected_md5 or got_md5 == expected_md5) else f"MD5 MISMATCH ({got_md5} != {expected_md5})"
    print(f"  [DONE] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB, {status})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="/home/rizwanqureshi12/foundation_model/data/clinical_imc")
    parser.add_argument("--download", action="store_true", help="Download compact single-cell + clinical files")
    parser.add_argument("--max-mb", type=float, default=2500.0, help="Max file size in MB to auto-download")
    parser.add_argument("--summary-json", type=str, default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    manifest: dict = {}

    for key, info in RECORDS.items():
        rid = info["record_id"]
        print(f"\n=== {key} (Zenodo {rid}): {info['citation']} ===", flush=True)
        try:
            rec = fetch_record(rid)
        except Exception as exc:
            print(f"  [ERROR] Failed to fetch record {rid}: {exc}", flush=True)
            manifest[key] = {"error": str(exc)}
            continue

        title = rec.get("metadata", {}).get("title", "")
        access = rec.get("metadata", {}).get("access_right", "")
        files = rec.get("files", [])
        print(f"  Title:  {title}", flush=True)
        print(f"  Access: {access} | Files: {len(files)}", flush=True)
        fentries = []
        for fobj in files:
            fname = fobj["key"]
            fsize = int(fobj.get("size", 0))
            furl = fobj["links"]["self"]
            csum = fobj.get("checksum", "")
            md5 = csum.split(":", 1)[1] if csum.startswith("md5:") else None
            dl_flag = should_download(fname, fsize, args.max_mb)
            tag = "[SELECT]" if dl_flag else "[skip]  "
            print(f"    {tag} {fname:55s} {fsize / 1e6:8.2f} MB", flush=True)
            fentries.append({"name": fname, "size_mb": round(fsize / 1e6, 2), "selected": dl_flag, "url": furl, "md5": md5})
            if args.download and dl_flag:
                download_file(furl, out_dir / key / fname, expected_md5=md5)

        manifest[key] = {"record_id": rid, "title": title, "access": access, "files": fentries}

    if args.summary_json:
        p = Path(args.summary_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"\nSaved manifest -> {p}", flush=True)


if __name__ == "__main__":
    main()
