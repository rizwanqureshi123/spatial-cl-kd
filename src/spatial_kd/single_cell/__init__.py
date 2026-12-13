"""Native single-cell .h5ad spatial niche Continual Low-Rank KD (SpatialCL-KD)."""

from spatial_kd.single_cell.data import (
    CONTINUAL_STAGES,
    ZERO_SHOT_COHORT,
    SingleCellNicheDataset,
    collate_niche_batch,
)
from spatial_kd.single_cell.model import SpatialCLKDModel

__all__ = [
    "CONTINUAL_STAGES",
    "SingleCellNicheDataset",
    "SpatialCLKDModel",
    "ZERO_SHOT_COHORT",
    "collate_niche_batch",
]
