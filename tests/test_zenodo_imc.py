"""Unit tests for the Zenodo public IMC registry, manifest builder, and pixel-cell pooling."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_zenodo_catalog_integrity() -> None:
    from spatial_kd.imaging.zenodo_imc import STARTER_PACK_KEYS, ZENODO_IMC_CATALOG

    assert len(ZENODO_IMC_CATALOG) == 9
    for key in STARTER_PACK_KEYS:
        assert key in ZENODO_IMC_CATALOG
        study = ZENODO_IMC_CATALOG[key]
        assert study.record_id.isdigit()
        assert study.priority_tier == "starter_pack"
        assert study.num_images > 0


def test_panel_mapping_and_manifest_builder(tmp_path: Path) -> None:
    from spatial_kd.imaging.zenodo_imc import (
        build_standard_cohort_manifest,
        ensure_chw_layout,
        extract_cell_features_from_mask,
        extract_image_crops,
        standardize_multiplex_stack,
    )

    cohort_dir = tmp_path / "desharnais_mock"
    (cohort_dir / "images").mkdir(parents=True)
    (cohort_dir / "masks").mkdir(parents=True)

    # Create mock panel CSV and ESM-2 cache
    (cohort_dir / "panel.csv").write_text(
        "channel,name\n0,Pan-CK\n1,CD8a\n2,PD-L1\n3,alpha-SMA\n4,FOXP3\n",
        encoding="utf-8",
    )
    esm_path = tmp_path / "esm2_mock.npz"
    rng = np.random.default_rng(0)
    np.savez(
        esm_path,
        PANCK=rng.standard_normal(640).astype(np.float32),
        CD8A=rng.standard_normal(640).astype(np.float32),
        PDL1=rng.standard_normal(640).astype(np.float32),
        SMA=rng.standard_normal(640).astype(np.float32),
        FOXP3=rng.standard_normal(640).astype(np.float32),
    )

    # Touch paired image + mask TIFFs (works even without tifffile installed)
    (cohort_dir / "images" / "P01_ROI1.tiff").write_bytes(b"II*\x00")
    (cohort_dir / "masks" / "P01_ROI1_mask.tiff").write_bytes(b"II*\x00")
    (cohort_dir / "clinical.csv").write_text("roi_id,subtype\np01_roi1,LUAD\n", encoding="utf-8")

    manifest = build_standard_cohort_manifest(
        cohort_dir=cohort_dir,
        study_key="desharnais_2025",
        esm2_cache_path=esm_path,
        write_json=True,
    )
    assert (cohort_dir / "cohort_manifest.json").is_file()
    loaded = json.loads((cohort_dir / "cohort_manifest.json").read_text(encoding="utf-8"))
    assert loaded["num_rois"] == 1
    assert loaded["num_paired_masks"] == 1
    assert loaded["rois"][0]["mask_path"] == "masks/P01_ROI1_mask.tiff"
    assert loaded["panel_esm2_report"]["num_raw_channels"] == 5
    # Verify panel report matches ESM-2 cache if pandas is installed
    if loaded["panel_esm2_report"] is not None:
        assert loaded["panel_esm2_report"]["num_in_esm2_cache"] == 5

    # Verify CHW layout, standardization, cropping, and cell-mask pooling
    hwc = rng.uniform(0, 10, size=(96, 112, 5)).astype(np.float32)
    chw = ensure_chw_layout(hwc, expected_channels=5)
    assert chw.shape == (5, 96, 112)
    std = standardize_multiplex_stack(chw)
    assert std.shape == (5, 96, 112)
    assert float(std.min()) >= -4.0 and float(std.max()) <= 6.0

    crops = extract_image_crops(std, crop_size=128, stride=128)
    assert crops.shape == (1, 5, 128, 128)

    dense_feat = np.zeros((16, 16, 4), dtype=np.float32)
    dense_feat[:8, :8] = 2.0
    dense_feat[8:, 8:] = 5.0
    seg_mask = np.zeros((16, 16), dtype=np.int32)
    seg_mask[:8, :8] = 10
    seg_mask[8:, 8:] = 25
    cell_ids, cell_feats = extract_cell_features_from_mask(dense_feat, seg_mask)
    assert cell_ids.tolist() == [10, 25]
    assert np.allclose(cell_feats[0], 2.0)
    assert np.allclose(cell_feats[1], 5.0)
