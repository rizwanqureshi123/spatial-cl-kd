"""Zenodo public IMC cohort registry, resumable downloader, inspector, and manifest builder.

Covers 9 open-access CC BY / CC BY 4.0 Imaging Mass Cytometry (IMC) studies on Zenodo,
highlighting a compact 4-cohort starter pack (~3.8 GB total) with post-2024 cohorts
(Desharnais et al. 2025, IMMUcan 2025, Sorin et al. 2023, Jacob et al. 2026) for
external zero-shot evaluation against VirTues-SP32 and continual cross-organ adaptation.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Optional
import urllib.error
import urllib.request
import zipfile

try:
    import numpy as np
except ImportError:  # pragma: no cover - allow pure-stdlib downloads without numpy
    np = None  # type: ignore[assignment]

try:
    from spatial_kd.data.marker_vocab import canonicalize_marker
except ImportError:  # pragma: no cover - fallback when marker_vocab deps (numpy) are absent
    def canonicalize_marker(raw_name: str) -> Optional[str]:
        s = re.sub(r"\([^)]*\)", "", str(raw_name)).strip().upper()
        s = re.sub(r"[^A-Z0-9]+", "", s)
        return s or None

try:
    import tifffile
except ImportError:  # pragma: no cover - optional in minimal test envs
    tifffile = None


@dataclass(frozen=True)
class ZenodoIMCStudy:
    """Metadata for a public Zenodo IMC dataset."""

    key: str
    record_id: str
    study: str
    cancer_tissue: str
    num_images: int
    approx_gb: float
    modality: str  # "imc_images" | "single_cell_tables"
    priority_tier: str  # "starter_pack" | "extended"
    preferred_files: tuple[str, ...]
    zenodo_url: str
    paper_doi: str
    notes: str


ZENODO_IMC_CATALOG: dict[str, ZenodoIMCStudy] = {
    "desharnais_2025": ZenodoIMCStudy(
        key="desharnais_2025",
        record_id="14625562",
        study="Desharnais et al., Nature Communications 2025",
        cancer_tissue="Lung adenocarcinoma (LUAD) & squamous cell carcinoma (LUSC)",
        num_images=204,
        approx_gb=0.8,
        modality="imc_images",
        priority_tier="starter_pack",
        preferred_files=("LUSC_LUADzenodo.zip",),
        zenodo_url="https://doi.org/10.5281/zenodo.14625562",
        paper_doi="https://doi.org/10.1038/s41467-025-56546-x",
        notes="Post-VirTues 2025 cohort (0.8 GB): 204 multi-patient TIFF stacks + nuclear masks + LUAD/LUSC subtyping.",
    ),
    "immucan_2025": ZenodoIMCStudy(
        key="immucan_2025",
        record_id="12912567",
        study="Eling et al., Cell Reports Methods 2025 (IMMUcan)",
        cancer_tissue="Bladder, breast, head & neck (SCCHN), colorectal (CRC), lung (NSCLC)",
        num_images=179,
        approx_gb=0.9,
        modality="imc_images",
        priority_tier="starter_pack",
        preferred_files=("images_masks.zip",),
        zenodo_url="https://zenodo.org/records/12912567",
        paper_doi="https://doi.org/10.1016/j.crmeth.2025.101170",
        notes="Post-VirTues 2025 5-cancer pan-cancer IMC cohort (0.9 GB): 179 image stacks + cell masks.",
    ),
    "sorin_2023": ZenodoIMCStudy(
        key="sorin_2023",
        record_id="7760826",
        study="Sorin et al., Nature 2023",
        cancer_tissue="Lung adenocarcinoma (416 patients)",
        num_images=536,
        approx_gb=2.1,
        modality="imc_images",
        priority_tier="starter_pack",
        preferred_files=("LungData.zip",),
        zenodo_url="https://doi.org/10.5281/zenodo.7760826",
        paper_doi="https://doi.org/10.1038/s41586-022-05672-3",
        notes="Large multi-patient lung IMC atlas (2.1 GB): 536 8-bit TIFF stacks + nuclear masks + clinical/survival outcomes.",
    ),
    "jacob_2026": ZenodoIMCStudy(
        key="jacob_2026",
        record_id="19113819",
        study="Jacob et al., Nature Communications 2026",
        cancer_tissue="High-grade serous ovarian cancer (HGSOC)",
        num_images=302,
        approx_gb=0.2,
        modality="single_cell_tables",
        priority_tier="starter_pack",
        preferred_files=(),  # download all table files in deposit
        zenodo_url="https://zenodo.org/records/19113819",
        paper_doi="https://doi.org/10.1038/s41467-026-74585-w",
        notes="Brand-new 2026 unseen ovarian cancer single-cell IMC tables (302 cores) for zero-shot SpatialCL-KD-Base eval.",
    ),
    "danenberg_2022": ZenodoIMCStudy(
        key="danenberg_2022",
        record_id="6036188",
        study="Danenberg et al., Nature Genetics 2022",
        cancer_tissue="Breast cancer (METABRIC)",
        num_images=794,
        approx_gb=6.7,
        modality="imc_images",
        priority_tier="extended",
        preferred_files=("MBTMEStrIMCPublic.zip",),
        zenodo_url="https://doi.org/10.5281/zenodo.6036188",
        paper_doi="https://doi.org/10.1038/s41588-022-01041-y",
        notes="METABRIC breast IMC cohort (6.7 GB): 794 image stacks + cell masks + PAM50/clinical metadata.",
    ),
    "cords_2023": ZenodoIMCStudy(
        key="cords_2023",
        record_id="7540604",
        study="Cords et al., Nature Communications 2023",
        cancer_tissue="Breast cancer",
        num_images=109,
        approx_gb=7.1,
        modality="imc_images",
        priority_tier="extended",
        preferred_files=("ometiff.zip", "Cell Masks.zip"),
        zenodo_url="https://zenodo.org/records/7540604",
        paper_doi="https://doi.org/10.1038/s41467-023-39762-1",
        notes="Full 109 OME-TIFF breast cancer cohort + cell masks (7.1 GB).",
    ),
    "jackson_2020": ZenodoIMCStudy(
        key="jackson_2020",
        record_id="3518284",
        study="Jackson et al., Nature 2020",
        cancer_tissue="Breast cancer & liver control cores",
        num_images=743,
        approx_gb=11.4,
        modality="imc_images",
        priority_tier="extended",
        preferred_files=("OMEandSingleCellMasks.zip",),
        zenodo_url="https://doi.org/10.5281/zenodo.3518284",
        paper_doi="https://doi.org/10.1038/s41586-019-1876-x",
        notes="Large 743 OME-TIFF breast cancer + liver control cohort + masks (11.4 GB).",
    ),
    "barone_2026": ZenodoIMCStudy(
        key="barone_2026",
        record_id="13947395",
        study="Barone et al., EMBO Reports 2026",
        cancer_tissue="Lung adenocarcinoma & paired healthy lung",
        num_images=10,
        approx_gb=2.9,
        modality="imc_images",
        priority_tier="extended",
        preferred_files=("OT3 - Lung TMA block 1.zip", "masks.zip"),
        zenodo_url="https://zenodo.org/records/13947395",
        paper_doi="https://doi.org/10.1038/s44319-026-00732-5",
        notes="2026 paired lung adenocarcinoma & healthy lung IMC cohort (10 images, raw acquisition + masks).",
    ),
    "xi_2026": ZenodoIMCStudy(
        key="xi_2026",
        record_id="18265339",
        study="Xi et al., medRxiv 2026",
        cancer_tissue="Tumor-draining lymph nodes, non-small cell lung cancer (NSCLC)",
        num_images=104,
        approx_gb=16.2,
        modality="imc_images",
        priority_tier="extended",
        preferred_files=("Steinbock_Result.zip",),
        zenodo_url="https://zenodo.org/records/18265339",
        paper_doi="https://doi.org/10.64898/2026.01.12.25343268",
        notes="2026 NSCLC tumor-draining lymph nodes (104 images; Steinbock processed output 16.2 GB).",
    ),
}

STARTER_PACK_KEYS: tuple[str, ...] = (
    "desharnais_2025",
    "immucan_2025",
    "sorin_2023",
    "jacob_2026",
)


def fetch_zenodo_record_files(record_id: str, timeout: int = 30) -> list[dict[str, Any]]:
    """Query the public Zenodo REST API for a record's file entries."""
    url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "SpatialCL-KD/0.3.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    out: list[dict[str, Any]] = []
    for f in payload.get("files", []):
        key = str(f.get("key") or f.get("filename") or "")
        links = f.get("links") or {}
        dl_url = links.get("self") or links.get("download") or ""
        checksum = str(f.get("checksum") or "")
        md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
        out.append(
            {
                "key": key,
                "size": int(f.get("size") or 0),
                "md5": md5,
                "download_url": dl_url,
            }
        )
    return out


def select_record_files(
    files: list[dict[str, Any]],
    study: ZenodoIMCStudy,
    download_all_files: bool = False,
) -> list[dict[str, Any]]:
    """Pick preferred files (plus lightweight CSV/TSV/metadata companions) from a Zenodo record."""
    if download_all_files or not study.preferred_files:
        return files

    preferred_lower = {p.lower() for p in study.preferred_files}
    selected: list[dict[str, Any]] = []
    for f in files:
        key_l = f["key"].lower()
        is_preferred = key_l in preferred_lower
        is_small_meta = (
            key_l.endswith((".csv", ".tsv", ".txt", ".json", ".xlsx", ".h5ad", ".md"))
            and f["size"] <= 200 * 1024 * 1024
        )
        if is_preferred or is_small_meta:
            selected.append(f)

    # Fallback if Zenodo renamed the archive slightly
    return selected if selected else files


def compute_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file_resumable(
    url: str,
    dest_path: Path,
    expected_size: Optional[int] = None,
    expected_md5: Optional[str] = None,
    timeout: int = 60,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """Stream-download a file with HTTP Range resume and optional MD5 verification."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        size_ok = expected_size is None or dest_path.stat().st_size == expected_size
        if size_ok:
            if expected_md5 is None or compute_md5(dest_path) == expected_md5:
                print(f"  [skip] {dest_path.name} already verified.", flush=True)
                return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    existing = part_path.stat().st_size if part_path.exists() else 0
    headers = {"User-Agent": "SpatialCL-KD/0.3.0"}
    mode = "wb"
    if existing > 0 and (expected_size is None or existing < expected_size):
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and part_path.exists():
            # Range not satisfiable -> restart cleanly
            part_path.unlink()
            existing = 0
            mode = "wb"
            req = urllib.request.Request(url, headers={"User-Agent": "SpatialCL-KD/0.3.0"})
            resp = urllib.request.urlopen(req, timeout=timeout)
        else:
            raise

    with resp:
        if resp.status == 200 and mode == "ab":
            # Server ignored Range header; restart from 0
            existing = 0
            mode = "wb"
        total = expected_size
        if total is None:
            cl = resp.headers.get("Content-Length")
            if cl is not None:
                total = existing + int(cl)

        downloaded = existing
        last_pct = -1
        with part_path.open(mode) as out_f:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                out_f.write(buf)
                downloaded += len(buf)
                if total and total > 0:
                    pct = int(100 * downloaded / total)
                    if pct >= last_pct + 10 or pct == 100:
                        print(
                            f"  [dl] {dest_path.name}: {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct}%)",
                            flush=True,
                        )
                        last_pct = pct

    if expected_md5 is not None:
        actual_md5 = compute_md5(part_path)
        if actual_md5 != expected_md5:
            raise ValueError(
                f"MD5 mismatch for {dest_path.name}: expected {expected_md5}, got {actual_md5}"
            )

    part_path.replace(dest_path)
    return dest_path


def safe_extract_zip(zip_path: Path, target_dir: Path) -> Path:
    """Safely extract a zip archive preventing path traversal (zip-slip)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_dir / member.filename).resolve()
            if not str(member_path).startswith(str(target_resolved)):
                raise RuntimeError(f"Blocked unsafe zip path: {member.filename}")
        zf.extractall(target_dir)
    return target_dir


def _is_mask_path(path: Path) -> bool:
    s = "/".join(p.lower() for p in path.parts[-3:])
    return bool(re.search(r"(^|[/_\-.])(mask|masks|seg|segmentation|nuc|nuclear)([/_\-.]|$)", s))


def _is_tiff_path(path: Path) -> bool:
    n = path.name.lower()
    return n.endswith((".ome.tiff", ".ome.tif", ".tiff", ".tif"))


def _read_panel_markers_from_table(table_path: Path) -> list[str]:
    """Heuristically extract marker names from a panel/channel CSV or TSV file."""
    sep = "\t" if table_path.suffix.lower() == ".tsv" else ","
    try:
        with table_path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=sep)
            if not reader.fieldnames:
                return []
            cols_lower = {c.lower().strip(): c for c in reader.fieldnames if c}
            rows = []
            for idx, row in enumerate(reader):
                if idx >= 250:
                    break
                rows.append(row)
    except Exception:
        return []
    if not rows or not cols_lower:
        return []

    col_priority = (
        "target",
        "marker",
        "marker_name",
        "name",
        "protein",
        "channel_name",
        "label",
        "clean_target",
        "metal_target",
        "gene",
        "symbol",
    )
    chosen_col = None
    for cand in col_priority:
        if cand in cols_lower:
            chosen_col = cols_lower[cand]
            break
    if chosen_col is None:
        for c_l, c_orig in cols_lower.items():
            if any(tok in c_l for tok in ("target", "marker", "protein", "channel", "name")):
                chosen_col = c_orig
                break
    if chosen_col is None:
        return []

    return [str(r.get(chosen_col, "")).strip() for r in rows if str(r.get(chosen_col, "")).strip()]


def map_panel_to_esm2(
    raw_markers: Iterable[str],
    esm2_cache_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Canonicalize raw marker names and check coverage against an ESM-2 .npz cache."""
    esm_keys: set[str] = set()
    if esm2_cache_path is not None and Path(esm2_cache_path).is_file():
        if np is not None:
            npz = np.load(esm2_cache_path, allow_pickle=False)
            esm_keys = set(npz.files)
        else:
            with zipfile.ZipFile(esm2_cache_path, "r") as zf:
                esm_keys = {Path(n).stem for n in zf.namelist() if n.endswith(".npy")}

    mapped: list[dict[str, Any]] = []
    missing_from_esm2: list[str] = []
    covered = 0
    for idx, raw in enumerate(raw_markers):
        canon = canonicalize_marker(raw)
        in_esm2 = bool(canon is not None and canon in esm_keys)
        if in_esm2:
            covered += 1
        elif canon is not None and esm_keys:
            missing_from_esm2.append(canon)
        mapped.append(
            {
                "channel_idx": idx,
                "raw_name": raw,
                "canonical": canon,
                "in_esm2_cache": in_esm2,
            }
        )

    return {
        "num_raw_channels": len(mapped),
        "num_canonical": sum(1 for m in mapped if m["canonical"] is not None),
        "num_in_esm2_cache": covered,
        "missing_from_esm2": sorted(set(missing_from_esm2)),
        "channels": mapped,
    }


def inspect_downloaded_cohort(
    cohort_dir: Path,
    study_key: Optional[str] = None,
    esm2_cache_path: Optional[Path] = None,
    max_probe_tiffs: int = 3,
) -> dict[str, Any]:
    """Scan a downloaded Zenodo IMC directory for images, masks, panels, and metadata."""
    cohort_dir = Path(cohort_dir)
    all_files = sorted(
        p for p in cohort_dir.rglob("*") if p.is_file() and not p.name.startswith(".") and "__MACOSX" not in p.parts
    )

    image_tiffs: list[Path] = []
    mask_tiffs: list[Path] = []
    panel_tables: list[Path] = []
    metadata_tables: list[Path] = []
    h5ad_files: list[Path] = []
    rds_files: list[Path] = []

    for p in all_files:
        n_low = p.name.lower()
        if _is_tiff_path(p):
            if _is_mask_path(p):
                mask_tiffs.append(p)
            else:
                image_tiffs.append(p)
        elif n_low.endswith((".csv", ".tsv")):
            if any(k in n_low for k in ("panel", "marker", "channel")):
                panel_tables.append(p)
            else:
                metadata_tables.append(p)
        elif n_low.endswith(".h5ad"):
            h5ad_files.append(p)
        elif n_low.endswith(".rds"):
            rds_files.append(p)

    # Probe shapes of first few image and mask TIFFs
    sample_image_shapes: list[dict[str, Any]] = []
    sample_mask_shapes: list[dict[str, Any]] = []
    if tifffile is not None:
        for p in image_tiffs[:max_probe_tiffs]:
            try:
                with tifffile.TiffFile(p) as tf:
                    s = tf.series[0]
                    sample_image_shapes.append(
                        {"file": str(p.relative_to(cohort_dir)), "shape": list(s.shape), "dtype": str(s.dtype)}
                    )
            except Exception as exc:
                sample_image_shapes.append({"file": str(p.relative_to(cohort_dir)), "error": str(exc)})
        for p in mask_tiffs[:max_probe_tiffs]:
            try:
                with tifffile.TiffFile(p) as tf:
                    s = tf.series[0]
                    sample_mask_shapes.append(
                        {"file": str(p.relative_to(cohort_dir)), "shape": list(s.shape), "dtype": str(s.dtype)}
                    )
            except Exception as exc:
                sample_mask_shapes.append({"file": str(p.relative_to(cohort_dir)), "error": str(exc)})

    panel_report: Optional[dict[str, Any]] = None
    chosen_panel: Optional[str] = None
    for pt in panel_tables:
        markers = _read_panel_markers_from_table(pt)
        if markers:
            chosen_panel = str(pt.relative_to(cohort_dir))
            panel_report = map_panel_to_esm2(markers, esm2_cache_path=esm2_cache_path)
            break

    study_meta = asdict(ZENODO_IMC_CATALOG[study_key]) if study_key in ZENODO_IMC_CATALOG else None
    return {
        "study_key": study_key,
        "cohort_dir": str(cohort_dir.resolve()),
        "study_meta": study_meta,
        "counts": {
            "image_tiffs": len(image_tiffs),
            "mask_tiffs": len(mask_tiffs),
            "panel_tables": len(panel_tables),
            "metadata_tables": len(metadata_tables),
            "h5ad_files": len(h5ad_files),
            "rds_files": len(rds_files),
        },
        "sample_image_shapes": sample_image_shapes,
        "sample_mask_shapes": sample_mask_shapes,
        "panel_file": chosen_panel,
        "panel_esm2_report": panel_report,
        "metadata_tables": [str(p.relative_to(cohort_dir)) for p in metadata_tables[:20]],
        "h5ad_files": [str(p.relative_to(cohort_dir)) for p in h5ad_files[:20]],
    }


def _stem_key(path: Path) -> str:
    n = path.name.lower()
    for suf in (".ome.tiff", ".ome.tif", ".tiff", ".tif"):
        if n.endswith(suf):
            n = n[: -len(suf)]
            break
    # Strip common mask suffixes to match image <-> mask stems
    n = re.sub(r"([_\-.]?)(mask|masks|seg|segmentation|nuc|nuclear)$", "", n)
    return n


def build_standard_cohort_manifest(
    cohort_dir: Path,
    study_key: Optional[str] = None,
    esm2_cache_path: Optional[Path] = None,
    write_json: bool = True,
) -> dict[str, Any]:
    """Create a standardized cohort_manifest.json pairing IMC images, masks, and panel metadata."""
    cohort_dir = Path(cohort_dir)
    inspection = inspect_downloaded_cohort(
        cohort_dir, study_key=study_key, esm2_cache_path=esm2_cache_path
    )

    all_tiffs = sorted(
        p
        for p in cohort_dir.rglob("*")
        if p.is_file() and _is_tiff_path(p) and not p.name.startswith(".") and "__MACOSX" not in p.parts
    )
    img_paths = [p for p in all_tiffs if not _is_mask_path(p)]
    mask_paths = [p for p in all_tiffs if _is_mask_path(p)]
    mask_by_stem = {_stem_key(m): m for m in mask_paths}

    rois: list[dict[str, Any]] = []
    for img_p in img_paths:
        sk = _stem_key(img_p)
        m_p = mask_by_stem.get(sk)
        # Infer patient/core ID prefix heuristically (first token before _ or -)
        patient_guess = re.split(r"[_\-]", sk)[0] if sk else sk
        rois.append(
            {
                "roi_id": sk,
                "patient_id_guess": patient_guess,
                "image_path": str(img_p.relative_to(cohort_dir)),
                "mask_path": str(m_p.relative_to(cohort_dir)) if m_p is not None else None,
            }
        )

    manifest = {
        "schema_version": "1.0",
        "study_key": study_key,
        "cohort_dir": str(cohort_dir.resolve()),
        "panel_file": inspection["panel_file"],
        "panel_esm2_report": inspection["panel_esm2_report"],
        "metadata_tables": inspection["metadata_tables"],
        "h5ad_files": inspection["h5ad_files"],
        "num_rois": len(rois),
        "num_paired_masks": sum(1 for r in rois if r["mask_path"] is not None),
        "rois": rois,
    }
    if write_json:
        out_path = cohort_dir / "cohort_manifest.json"
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def ensure_chw_layout(arr: np.ndarray, expected_channels: Optional[int] = None) -> np.ndarray:
    """Normalize a 3D multiplex TIFF array to [C, H, W] float32."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D multiplex array, got shape {arr.shape}")
    if expected_channels is not None:
        if arr.shape[0] == expected_channels:
            return arr.astype(np.float32, copy=False)
        if arr.shape[-1] == expected_channels:
            return np.moveaxis(arr, -1, 0).astype(np.float32, copy=False)
    # Heuristic: channel axis is the smallest dimension (typically 8..80 vs 200..2000 px)
    if arr.shape[-1] < arr.shape[0] and arr.shape[-1] <= 128:
        arr = np.moveaxis(arr, -1, 0)
    return arr.astype(np.float32, copy=False)


def standardize_multiplex_stack(img: np.ndarray) -> np.ndarray:
    """VirTues-style quantile clipping (99%) + log1p + per-channel z-score."""
    out = np.empty_like(img, dtype=np.float32)
    for c in range(img.shape[0]):
        ch = np.maximum(img[c].astype(np.float32), 0.0)
        q99 = float(np.quantile(ch, 0.99))
        if q99 > 0:
            ch = np.clip(ch, 0.0, q99)
        ch = np.log1p(ch)
        mu = float(ch.mean())
        sd = float(ch.std()) + 1e-5
        out[c] = (ch - mu) / sd
    return np.clip(out, -4.0, 6.0)


def extract_image_crops(img: np.ndarray, crop_size: int = 128, stride: int = 96) -> np.ndarray:
    """Tile [C, H, W] stack into [N, C, crop_size, crop_size] crops (reflect-padding small ROIs)."""
    C, H, W = img.shape
    pad_h = max(0, crop_size - H)
    pad_w = max(0, crop_size - W)
    if pad_h > 0 or pad_w > 0:
        img = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        _, H, W = img.shape

    ys = list(range(0, max(1, H - crop_size + 1), stride))
    xs = list(range(0, max(1, W - crop_size + 1), stride))
    if ys[-1] + crop_size < H:
        ys.append(H - crop_size)
    if xs[-1] + crop_size < W:
        xs.append(W - crop_size)
    crops = [img[:, y : y + crop_size, x : x + crop_size] for y in ys for x in xs]
    return np.stack(crops, axis=0).astype(np.float32)


def extract_cell_features_from_mask(
    dense_feat_map: np.ndarray,
    seg_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pool dense [H, W, D] pixel/patch features over each integer cell ID > 0 in seg_mask [H, W].

    Returns:
      cell_ids: [N_cells] sorted integer cell IDs (> 0)
      cell_feats: [N_cells, D] float32 pooled embeddings
    """
    if dense_feat_map.shape[:2] != seg_mask.shape[:2]:
        raise ValueError(
            f"Shape mismatch: dense_feat_map {dense_feat_map.shape[:2]} vs seg_mask {seg_mask.shape[:2]}"
        )
    H, W, D = dense_feat_map.shape
    flat_mask = seg_mask.reshape(-1)
    valid = flat_mask > 0
    if not np.any(valid):
        return np.empty((0,), dtype=np.int64), np.empty((0, D), dtype=np.float32)

    valid_ids = flat_mask[valid].astype(np.int64)
    valid_feats = dense_feat_map.reshape(-1, D)[valid].astype(np.float64)
    uniq_ids, inv = np.unique(valid_ids, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)[:, None]
    sums = np.zeros((len(uniq_ids), D), dtype=np.float64)
    np.add.at(sums, inv, valid_feats)
    return uniq_ids, (sums / np.maximum(counts, 1.0)).astype(np.float32)
