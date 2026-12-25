"""Fast pre-sharded single-cell spatial proteomics niche dataset for .h5ad cohorts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from spatial_kd.data.marker_vocab import MarkerVocabulary, canonicalize_marker

# 4-Stage Real-World Hospital / Platform Arrival Stream for the 7 Pop!_OS Cohorts
CONTINUAL_STAGES: list[dict[str, Any]] = [
    {
        "stage_id": 1,
        "name": "stage1_cycif_intestine",
        "description": "CycIF Intestine (CRC) - Base Unlabeled Pretraining",
        "cohorts": ["CycIF_human_Intestine_intestine_LinCell-10"],
    },
    {
        "stage_id": 2,
        "name": "stage2_cycif_brain",
        "description": "CycIF Brain (Glioma) - Organ Shift",
        "cohorts": ["CycIF_human_Brain_glioma_Coy-11"],
    },
    {
        "stage_id": 3,
        "name": "stage3_codex_intestine_brain",
        "description": "CODEX Intestine + Brain Immunotherapy - Platform Shift",
        "cohorts": [
            "CODEX_human_Intestine_Intestine_Hickey_35",
            "CODEX_human_Brain_glioma_f9hfcfyt93-1",
        ],
    },
    {
        "stage_id": 4,
        "name": "stage4_imc_bladder_breast",
        "description": "IMC Bladder + Breast - Mass Cytometry & Unseen Organ Shift",
        "cohorts": [
            "IMC_human_Bladder_genitourinary_ElingSchulz-28",
            "IMC_human_Breast_breast_Cords-33",
        ],
    },
]

# Permanently untouched unseen organ + disease cohort for Zero-Shot Emergence Curve
ZERO_SHOT_COHORT = "CODEX_human_Skin_ctcl_schuerch-16"


class SingleCellNicheDataset(Dataset):
    """Samples local k-NN spatial niches directly from pre-sharded .npz files.

    Each item returns a center anchor cell plus its K-1 spatial nearest neighbors
    along with relative 2D coordinates, protein expression [K, M], ESM-2 marker vectors,
    and all available biological/clinical ground-truth labels.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        cohorts: list[str],
        split: str,
        vocab: MarkerVocabulary,
        k_neighbors: int = 16,
        max_cells_per_cohort: int | None = None,
        seed: int = 42,
        exclude_markers: set[str] | list[str] | None = None,
        include_markers: set[str] | list[str] | None = None,
        fov_whitelist: set[int] | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.shard_dir = Path(shard_dir)
        self.cohorts = cohorts
        self.split = split
        self.vocab = vocab
        self.k_neighbors = k_neighbors
        self.exclude_markers: set[str] = (
            {canonicalize_marker(m) for m in exclude_markers} if exclude_markers else set()
        )
        self.include_markers: set[str] | None = (
            {canonicalize_marker(m) for m in include_markers} if include_markers else None
        )
        self.fov_whitelist: set[int] | None = (
            {int(f) for f in fov_whitelist} if fov_whitelist is not None else None
        )

        meta_path = self.shard_dir / "shards_index.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Shard index not found at {meta_path}. Run scripts/prepare_pop_os_shards.py first."
            )
        with meta_path.open("r", encoding="utf-8") as f:
            self.index_meta = json.load(f)

        self.cohort_data: list[dict[str, Any]] = []
        self.sample_map: list[tuple[int, int]] = []  # (cohort_slot, cell_idx)
        rng = np.random.default_rng(seed)

        for cohort_name in cohorts:
            shard_path = self.shard_dir / f"{cohort_name}_{split}.npz"
            if not shard_path.exists():
                continue
            z = np.load(shard_path, allow_pickle=False)
            x = z["X"]  # [N, M] float16/float32
            coords = z["coords"]  # [N, 2] float32
            knn = z["knn_idx"]  # [N, K_saved] int32
            markers = [str(m) for m in z["markers"].tolist()]
            if self.include_markers is not None:
                keep_idx = [
                    i for i, m in enumerate(markers) if canonicalize_marker(m) in self.include_markers
                ]
                if len(keep_idx) < 3:
                    continue
                x = x[:, keep_idx]
                markers = [markers[i] for i in keep_idx]
            if self.exclude_markers:
                keep_idx = [
                    i for i, m in enumerate(markers) if canonicalize_marker(m) not in self.exclude_markers
                ]
                if len(keep_idx) < 3:
                    continue
                x = x[:, keep_idx]
                markers = [markers[i] for i in keep_idx]
            marker_ids, marker_plm = self.vocab.encode_markers(markers)

            cohort_id = int(z["cohort_id"])
            cell_type = z["cell_type"] if "cell_type" in z else np.full(len(x), -1, dtype=np.int32)
            subtype = z["subtype"] if "subtype" in z else np.full(len(x), -1, dtype=np.int32)
            compartment = (
                z["compartment"] if "compartment" in z else np.full(len(x), -1, dtype=np.int32)
            )
            clinical = z["clinical"] if "clinical" in z else np.full(len(x), -1, dtype=np.int32)
            fov_id = z["fov_id"] if "fov_id" in z else np.zeros(len(x), dtype=np.int32)

            slot = len(self.cohort_data)
            self.cohort_data.append(
                {
                    "name": cohort_name,
                    "cohort_id": cohort_id,
                    "X": x,
                    "coords": coords,
                    "knn": knn,
                    "markers": markers,
                    "marker_ids": marker_ids,
                    "marker_plm": marker_plm,
                    "cell_type": cell_type,
                    "subtype": subtype,
                    "compartment": compartment,
                    "clinical": clinical,
                    "fov_id": fov_id,
                }
            )

            n_cells = len(x)
            if self.fov_whitelist is not None:
                valid_idx = np.where(np.isin(fov_id, list(self.fov_whitelist)))[0]
            else:
                valid_idx = np.arange(n_cells)
            if max_cells_per_cohort is not None and len(valid_idx) > max_cells_per_cohort:
                chosen = rng.choice(valid_idx, size=max_cells_per_cohort, replace=False)
                chosen.sort()
            else:
                chosen = valid_idx
            for idx in chosen:
                self.sample_map.append((slot, int(idx)))

    def __len__(self) -> int:
        return len(self.sample_map)

    def __getitem__(self, index: int) -> dict[str, Any]:
        slot, center_idx = self.sample_map[index]
        cd = self.cohort_data[slot]

        knn_row = cd["knn"][center_idx]
        k = min(self.k_neighbors, knn_row.shape[0])
        nbrs = knn_row[:k]

        expr = cd["X"][nbrs].astype(np.float32)  # [K, M]
        pos = cd["coords"][nbrs].astype(np.float32)  # [K, 2]
        rel_pos = pos - pos[0:1, :]
        # Scale local coordinates by niche RMS radius for platform/pixel-scale invariance
        scale = float(np.sqrt(np.mean(np.sum(rel_pos**2, axis=-1)))) + 1e-4
        rel_pos = np.clip(rel_pos / scale, -5.0, 5.0).astype(np.float32)

        return {
            "expr": torch.from_numpy(expr),
            "rel_pos": torch.from_numpy(rel_pos),
            "marker_ids": torch.from_numpy(cd["marker_ids"]),
            "marker_plm": torch.from_numpy(cd["marker_plm"]),
            "cell_type": int(cd["cell_type"][center_idx]),
            "subtype": int(cd["subtype"][center_idx]),
            "compartment": int(cd["compartment"][center_idx]),
            "clinical": int(cd["clinical"][center_idx]),
            "cohort_id": int(cd["cohort_id"]),
            "fov_id": int(cd["fov_id"][center_idx]),
        }


def collate_niche_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad variable-panel marker dimensions across mixed CODEX/CycIF/IMC batches."""
    bsz = len(batch)
    k = batch[0]["expr"].shape[0]
    m_max = max(item["expr"].shape[1] for item in batch)
    plm_dim = batch[0]["marker_plm"].shape[1]

    expr = torch.zeros((bsz, k, m_max), dtype=torch.float32)
    rel_pos = torch.zeros((bsz, k, 2), dtype=torch.float32)
    marker_ids = torch.zeros((bsz, m_max), dtype=torch.long)
    marker_plm = torch.zeros((bsz, m_max, plm_dim), dtype=torch.float32)
    marker_mask = torch.zeros((bsz, m_max), dtype=torch.bool)

    cell_type = torch.zeros((bsz,), dtype=torch.long)
    subtype = torch.zeros((bsz,), dtype=torch.long)
    compartment = torch.zeros((bsz,), dtype=torch.long)
    clinical = torch.zeros((bsz,), dtype=torch.long)
    cohort_id = torch.zeros((bsz,), dtype=torch.long)
    fov_id = torch.zeros((bsz,), dtype=torch.long)

    for i, item in enumerate(batch):
        m = item["expr"].shape[1]
        expr[i, :, :m] = item["expr"]
        rel_pos[i] = item["rel_pos"]
        marker_ids[i, :m] = item["marker_ids"]
        marker_plm[i, :m] = item["marker_plm"]
        marker_mask[i, :m] = True
        cell_type[i] = item["cell_type"]
        subtype[i] = item["subtype"]
        compartment[i] = item["compartment"]
        clinical[i] = item["clinical"]
        cohort_id[i] = item["cohort_id"]
        fov_id[i] = item["fov_id"]

    return {
        "expr": expr,
        "rel_pos": rel_pos,
        "marker_ids": marker_ids,
        "marker_plm": marker_plm,
        "marker_mask": marker_mask,
        "cell_type": cell_type,
        "subtype": subtype,
        "compartment": compartment,
        "clinical": clinical,
        "cohort_id": cohort_id,
        "fov_id": fov_id,
    }
