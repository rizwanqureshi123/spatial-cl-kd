"""Multi-cohort spatial proteomics datasets (real Pop!_OS manifest + synthetic 11-cohort benchmark)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from spatial_kd.config import DataConfig
from spatial_kd.data.marker_vocab import BIOLOGICAL_MODULES, MarkerVocabulary, canonicalize_marker


def normalize_multiplex_patch(
    arr: np.ndarray,
    method: str = "arcsinh_zscore",
    cofactor: float = 5.0,
) -> np.ndarray:
    """Per-channel normalization to harmonize IMC, CODEX, MIBI, and CyCIF intensity scales.

    Args:
        arr: Array of shape [M, H, W].
    """
    x = np.asarray(arr, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if method == "arcsinh_zscore":
        x = np.arcsinh(np.maximum(x, 0.0) / max(cofactor, 1e-6))
    elif method == "percentile_zscore":
        hi = np.percentile(x, 99.5, axis=(1, 2), keepdims=True)
        lo = np.percentile(x, 1.0, axis=(1, 2), keepdims=True)
        x = np.clip(x, lo, np.maximum(hi, lo + 1e-6))

    mean = x.mean(axis=(1, 2), keepdims=True)
    std = x.std(axis=(1, 2), keepdims=True) + 1e-5
    return ((x - mean) / std).astype(np.float32)


class SyntheticMultiCohortSpatialDataset(Dataset):
    """Biologically grounded 11-cohort multiplexed imaging simulator.

    Simulates:
      - 5 spatial tissue niche archetypes (Tumor Nest, Immune Margin, TLS, Fibrotic Stroma, Vascular)
      - Heterogeneous antibody marker panels across 11 cohorts (including unseen markers in LDO cohorts)
      - Realistic spatial patterns (tumor islands, immune rings, stromal bands, vessel tubes)
      - Cohort-specific batch effects (multiplicative gain, additive offset, background noise)
    """

    # 5 tissue niches -> biological module activation weights
    NICHE_PROFILES: list[dict[str, float]] = [
        {"epithelial_tumor": 2.2, "proliferation": 1.6, "nuclear": 1.0, "stroma_vascular": 0.3},
        {"epithelial_tumor": 1.1, "t_cell": 2.0, "myeloid": 1.5, "nuclear": 1.0},
        {"b_cell": 2.4, "t_cell": 1.8, "myeloid": 0.9, "nuclear": 1.2},
        {"stroma_vascular": 2.3, "myeloid": 0.8, "epithelial_tumor": 0.2, "nuclear": 0.8},
        {"stroma_vascular": 1.7, "myeloid": 1.7, "proliferation": 0.8, "t_cell": 0.6, "nuclear": 1.0},
    ]

    def __init__(
        self,
        vocab: MarkerVocabulary,
        cohort_indices: list[int],
        samples_per_cohort: int = 64,
        image_size: int = 32,
        seed: int = 42,
        split_offset: int = 0,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.cohort_indices = cohort_indices
        self.samples_per_cohort = samples_per_cohort
        self.image_size = image_size
        self.seed = seed
        self.split_offset = split_offset

        # Build full marker pool across biological modules
        self.marker_to_module: dict[str, str] = {}
        all_markers: list[str] = []
        for mod_name, members in BIOLOGICAL_MODULES.items():
            for m in members:
                canon = canonicalize_marker(m)
                self.marker_to_module[canon] = mod_name
                all_markers.append(canon)
        self.all_markers = sorted(set(all_markers))
        self.vocab.register_many(self.all_markers)

        # Assign distinct overlapping marker panels and batch parameters per cohort
        self.cohort_panels: dict[int, list[str]] = {}
        self.cohort_batch_params: dict[int, tuple[float, float, float]] = {}
        for c in range(max(cohort_indices) + 1):
            rng = np.random.default_rng(1000 + c * 37)
            panel_size = int(rng.integers(10, min(18, len(self.all_markers))))
            # Reserve 4 markers exclusively for high-index (LDO) cohorts to test zero-shot panel transfer
            if c < 9:
                pool = self.all_markers[:-4]
            else:
                pool = self.all_markers
            chosen = sorted(rng.choice(pool, size=min(panel_size, len(pool)), replace=False).tolist())
            self.cohort_panels[c] = chosen
            gain = float(rng.uniform(0.75, 1.35))
            offset = float(rng.uniform(-0.35, 0.35))
            noise_std = float(rng.uniform(0.15, 0.35))
            self.cohort_batch_params[c] = (gain, offset, noise_std)

        # Precompute normalized 2D spatial basis patterns
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, image_size, dtype=np.float32),
            np.linspace(-1.0, 1.0, image_size, dtype=np.float32),
            indexing="ij",
        )
        self._xx = xx
        self._yy = yy

    def __len__(self) -> int:
        return len(self.cohort_indices) * self.samples_per_cohort

    def _spatial_field(self, niche_id: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        cx, cy = float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.4))
        rad = np.sqrt((self._xx - cx) ** 2 + (self._yy - cy) ** 2)
        blob = np.exp(-((rad / 0.45) ** 2))
        ring = np.exp(-(((rad - 0.55) / 0.18) ** 2))
        band = 0.5 * (1.0 + np.sin(3.5 * (self._xx * np.cos(niche_id) + self._yy * np.sin(niche_id))))
        spots = np.exp(-(((self._xx + 0.35) ** 2 + (self._yy - 0.25) ** 2) / 0.08)) + np.exp(
            -(((self._xx - 0.35) ** 2 + (self._yy + 0.30) ** 2) / 0.08)
        )
        return {
            "epithelial_tumor": blob if niche_id in (0, 1) else 0.3 * band,
            "t_cell": ring if niche_id == 1 else (blob if niche_id == 2 else 0.25 * spots),
            "b_cell": blob if niche_id == 2 else 0.2 * spots,
            "myeloid": ring if niche_id in (1, 4) else 0.4 * spots,
            "proliferation": blob if niche_id == 0 else 0.4 * ring,
            "stroma_vascular": (1.0 - blob) if niche_id in (3, 4) else 0.3 * band,
            "nuclear": 0.6 + 0.4 * (0.5 * blob + 0.5 * band),
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        cohort_pos = idx // self.samples_per_cohort
        local_idx = idx % self.samples_per_cohort
        cohort_id = self.cohort_indices[cohort_pos]

        rng = np.random.default_rng(self.seed + self.split_offset * 100_000 + cohort_id * 10_000 + local_idx)
        niche_id = int(local_idx % len(self.NICHE_PROFILES))
        profile = self.NICHE_PROFILES[niche_id]
        fields = self._spatial_field(niche_id, rng)

        panel = self.cohort_panels[cohort_id]
        gain, offset, noise_std = self.cohort_batch_params[cohort_id]

        channels: list[np.ndarray] = []
        for marker in panel:
            mod = self.marker_to_module.get(marker, "nuclear")
            amp = profile.get(mod, 0.15) * float(rng.uniform(0.8, 1.25))
            base = amp * fields.get(mod, fields["nuclear"])
            # Apply cohort-specific technical variation (batch effect + shot noise)
            img = gain * np.maximum(base, 0.0) + offset + rng.normal(0.0, noise_std, size=base.shape)
            channels.append(img.astype(np.float32))

        raw = np.stack(channels, axis=0)
        normed = normalize_multiplex_patch(raw, method="zscore")
        marker_ids, marker_plm = self.vocab.encode_markers(panel)

        return {
            "image": torch.from_numpy(normed),
            "marker_ids": torch.from_numpy(marker_ids),
            "marker_plm": torch.from_numpy(marker_plm),
            "niche_label": niche_id,
            "cohort_id": cohort_id,
            "sample_id": f"c{cohort_id:02d}_s{self.split_offset}_{local_idx:05d}",
        }


class ManifestSpatialDataset(Dataset):
    """Loads real heterogeneous Pop!_OS spatial datasets from a JSON manifest.

    Supported per-dataset formats:
      - `npz_patches`: directory of `.npz` files containing `image` [M, H, W] and optional `label` / `markers`
      - `ometiff`: directory of `.ome.tif` / `.tif` multiplexed images tiled into `patch_size x patch_size` patches
      - `zarr`: directory or store of Zarr arrays [M, H, W]
      - `h5ad`: Spatial AnnData (`.h5ad`) rasterized around cell spatial coordinates into `[M, H, W]` patches
    """

    def __init__(
        self,
        manifest_path: str | Path,
        vocab: MarkerVocabulary,
        split: str = "train",
        image_size: int = 64,
        normalization: str = "arcsinh_zscore",
        arcsinh_cofactor: float = 5.0,
        teacher_cache: Any | None = None,
    ) -> None:
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.vocab = vocab
        self.split = split
        self.image_size = image_size
        self.normalization = normalization
        self.arcsinh_cofactor = arcsinh_cofactor
        self.teacher_cache = teacher_cache

        with self.manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        esm2_path = manifest.get("esm2_embeddings_path")
        if esm2_path and Path(esm2_path).exists():
            self.vocab.load_esm2_npz(esm2_path)

        self.index: list[dict[str, Any]] = []
        for cohort_idx, ds_spec in enumerate(manifest.get("datasets", [])):
            if ds_spec.get("split", "train") != split:
                continue
            markers = [canonicalize_marker(m) for m in ds_spec.get("markers", [])]
            self.vocab.register_many(markers)
            fmt = ds_spec.get("format", "npz_patches")
            ds_path = Path(ds_spec["path"])

            if fmt == "npz_patches":
                files = sorted(ds_path.glob("*.npz")) if ds_path.is_dir() else [ds_path]
                for fp in files:
                    self.index.append(
                        {
                            "format": "npz_patches",
                            "path": fp,
                            "markers": markers,
                            "cohort_id": cohort_idx,
                            "sample_id": f"{ds_spec['name']}::{fp.stem}",
                        }
                    )
            elif fmt == "ometiff":
                files = (
                    sorted(list(ds_path.glob("*.tif")) + list(ds_path.glob("*.tiff")))
                    if ds_path.is_dir()
                    else [ds_path]
                )
                for fp in files:
                    self.index.append(
                        {
                            "format": "ometiff",
                            "path": fp,
                            "markers": markers,
                            "cohort_id": cohort_idx,
                            "sample_id": f"{ds_spec['name']}::{fp.stem}",
                        }
                    )
            elif fmt == "zarr":
                self.index.append(
                    {
                        "format": "zarr",
                        "path": ds_path,
                        "markers": markers,
                        "cohort_id": cohort_idx,
                        "sample_id": f"{ds_spec['name']}::{ds_path.stem}",
                    }
                )
            elif fmt == "h5ad":
                self.index.append(
                    {
                        "format": "h5ad",
                        "path": ds_path,
                        "markers": markers,
                        "cohort_id": cohort_idx,
                        "sample_id": f"{ds_spec['name']}::{ds_path.stem}",
                    }
                )

    def __len__(self) -> int:
        return len(self.index)

    def _crop_or_pad(self, arr: np.ndarray) -> np.ndarray:
        m, h, w = arr.shape
        target = self.image_size
        out = np.zeros((m, target, target), dtype=np.float32)
        if h >= target and w >= target:
            top = (h - target) // 2
            left = (w - target) // 2
            out = arr[:, top : top + target, left : left + target].astype(np.float32)
        else:
            hh, ww = min(h, target), min(w, target)
            out[:, :hh, :ww] = arr[:, :hh, :ww].astype(np.float32)
        return out

    def _load_item_array(self, entry: dict[str, Any]) -> tuple[np.ndarray, list[str], int]:
        fmt = entry["format"]
        path: Path = entry["path"]
        markers: list[str] = entry["markers"]
        label = -1

        if fmt == "npz_patches":
            z = np.load(path, allow_pickle=True)
            arr = z["image"]
            if "markers" in z:
                markers = [canonicalize_marker(str(m)) for m in z["markers"].tolist()]
            if "label" in z:
                label = int(z["label"])
        elif fmt == "ometiff":
            import tifffile

            arr = tifffile.imread(str(path))
            if arr.ndim == 2:
                arr = arr[None, ...]
            elif arr.ndim == 3 and arr.shape[-1] == len(markers) and arr.shape[0] != len(markers):
                arr = np.transpose(arr, (2, 0, 1))
        elif fmt == "zarr":
            import zarr

            store = zarr.open(str(path), mode="r")
            arr = np.asarray(store)
        elif fmt == "h5ad":
            import anndata as ad

            adata = ad.read_h5ad(str(path))
            if not markers:
                markers = [canonicalize_marker(str(v)) for v in adata.var_names.tolist()]
            expr = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
            coords = adata.obsm["spatial"] if "spatial" in adata.obsm else np.zeros((len(adata), 2))
            arr = self._rasterize_cells(expr, coords, self.image_size)
        else:
            raise ValueError(f"Unsupported dataset format: {fmt}")

        arr = self._crop_or_pad(arr)
        arr = normalize_multiplex_patch(
            arr,
            method=self.normalization,
            cofactor=self.arcsinh_cofactor,
        )
        return arr, markers, label

    @staticmethod
    def _rasterize_cells(expr: np.ndarray, coords: np.ndarray, size: int) -> np.ndarray:
        """Rasterize cell-by-marker expression into a [M, size, size] spatial image."""
        n_cells, m = expr.shape
        grid = np.zeros((m, size, size), dtype=np.float32)
        if n_cells == 0:
            return grid
        xy = coords[:, :2].astype(np.float32)
        lo = xy.min(axis=0, keepdims=True)
        span = np.maximum(xy.max(axis=0, keepdims=True) - lo, 1e-6)
        norm_xy = (xy - lo) / span
        ix = np.clip((norm_xy[:, 0] * (size - 1)).astype(np.int64), 0, size - 1)
        iy = np.clip((norm_xy[:, 1] * (size - 1)).astype(np.int64), 0, size - 1)
        counts = np.zeros((size, size), dtype=np.float32)
        for c in range(n_cells):
            grid[:, iy[c], ix[c]] += expr[c]
            counts[iy[c], ix[c]] += 1.0
        grid /= np.maximum(counts[None, :, :], 1.0)
        return grid

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.index[idx]
        arr, markers, label = self._load_item_array(entry)
        marker_ids, marker_plm = self.vocab.encode_markers(markers)
        sample: dict[str, Any] = {
            "image": torch.from_numpy(arr),
            "marker_ids": torch.from_numpy(marker_ids),
            "marker_plm": torch.from_numpy(marker_plm),
            "niche_label": label,
            "cohort_id": entry["cohort_id"],
            "sample_id": entry["sample_id"],
        }
        if self.teacher_cache is not None:
            cached = self.teacher_cache.get(entry["sample_id"])
            if cached:
                sample["teacher_targets"] = cached
        return sample


def build_datasets(
    cfg: DataConfig,
    plm_dim: int = 640,
    seed: int = 42,
    teacher_cache: Any | None = None,
) -> tuple[MarkerVocabulary, Dataset, Dataset, Dataset]:
    """Construct (vocab, train_ds, val_id_ds, test_ldo_ds)."""
    vocab = MarkerVocabulary(plm_dim=plm_dim)
    if cfg.esm2_embeddings_path and Path(cfg.esm2_embeddings_path).exists():
        vocab.load_esm2_npz(cfg.esm2_embeddings_path)

    if cfg.use_synthetic or not cfg.manifest_path:
        n_train_cohorts = max(1, cfg.num_cohorts - cfg.ldo_cohorts)
        train_cohorts = list(range(n_train_cohorts))
        ldo_cohorts = list(range(n_train_cohorts, cfg.num_cohorts))

        train_ds = SyntheticMultiCohortSpatialDataset(
            vocab=vocab,
            cohort_indices=train_cohorts,
            samples_per_cohort=cfg.samples_per_cohort,
            image_size=cfg.image_size,
            seed=seed,
            split_offset=0,
        )
        val_id_ds = SyntheticMultiCohortSpatialDataset(
            vocab=vocab,
            cohort_indices=train_cohorts,
            samples_per_cohort=max(16, cfg.samples_per_cohort // 3),
            image_size=cfg.image_size,
            seed=seed,
            split_offset=1,
        )
        test_ldo_ds = SyntheticMultiCohortSpatialDataset(
            vocab=vocab,
            cohort_indices=ldo_cohorts,
            samples_per_cohort=max(24, cfg.samples_per_cohort // 2),
            image_size=cfg.image_size,
            seed=seed,
            split_offset=2,
        )
        return vocab, train_ds, val_id_ds, test_ldo_ds

    train_ds = ManifestSpatialDataset(
        manifest_path=cfg.manifest_path,
        vocab=vocab,
        split="train",
        image_size=cfg.image_size,
        normalization=cfg.normalization,
        arcsinh_cofactor=cfg.arcsinh_cofactor,
        teacher_cache=teacher_cache,
    )
    val_id_ds = ManifestSpatialDataset(
        manifest_path=cfg.manifest_path,
        vocab=vocab,
        split="val_id",
        image_size=cfg.image_size,
        normalization=cfg.normalization,
        arcsinh_cofactor=cfg.arcsinh_cofactor,
        teacher_cache=teacher_cache,
    )
    test_ldo_ds = ManifestSpatialDataset(
        manifest_path=cfg.manifest_path,
        vocab=vocab,
        split="test_ldo",
        image_size=cfg.image_size,
        normalization=cfg.normalization,
        arcsinh_cofactor=cfg.arcsinh_cofactor,
        teacher_cache=teacher_cache,
    )
    return vocab, train_ds, val_id_ds, test_ldo_ds
