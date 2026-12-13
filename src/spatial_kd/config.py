"""Configuration dataclasses for SpatialKD-FM."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

KDMode = Literal[
    "baseline_mae",
    "compression",
    "multi_teacher",
    "cross_modal",
    "self_distill",
    "low_rank_kd",
    "hybrid_low_rank",
]


@dataclass
class DataConfig:
    manifest_path: str | None = None
    esm2_embeddings_path: str | None = None
    use_synthetic: bool = True
    num_cohorts: int = 11
    ldo_cohorts: int = 2
    samples_per_cohort: int = 64
    image_size: int = 32
    patch_size: int = 8
    max_markers_per_step: int = 16
    normalization: Literal["arcsinh_zscore", "percentile_zscore", "zscore"] = "arcsinh_zscore"
    arcsinh_cofactor: float = 5.0
    num_workers: int = 0


@dataclass
class ModelConfig:
    image_size: int = 32
    patch_size: int = 8
    plm_dim: int = 640
    d_model: int = 192
    depth: int = 4
    num_heads: int = 6
    mlp_ratio: float = 3.0
    dropout: float = 0.1
    low_rank_backbone: bool = False
    backbone_rank_ratio: float = 0.5
    grad_checkpointing: bool = False


@dataclass
class DistillationConfig:
    kd_mode: KDMode = "low_rank_kd"
    # Teacher dimensions (keyed by teacher name for multi-teacher RADIO mode)
    teacher_dims: dict[str, int] = field(
        default_factory=lambda: {
            "virtues": 384,
            "pathology": 256,
            "cohort_specialist": 256,
        }
    )
    teacher_weights: dict[str, float] = field(
        default_factory=lambda: {
            "virtues": 1.0,
            "pathology": 0.5,
            "cohort_specialist": 0.5,
        }
    )
    teacher_cache_dir: str | None = None
    # Low-rank KD hyperparameters
    kd_rank: int = 64
    svd_weight: float = 1.0
    gram_weight: float = 0.5
    # Compression / RADIO hyperparameters
    cosine_weight: float = 1.0
    smooth_l1_weight: float = 0.5
    # Cross-modal hyperparameters
    cross_modal_temp: float = 0.1
    cross_modal_nce_weight: float = 0.5
    cross_modal_rel_weight: float = 0.5
    # Self-distillation (DINOv2 / iBOT / I-JEPA) hyperparameters
    ema_momentum: float = 0.996
    num_prototypes: int = 256
    student_temp: float = 0.1
    teacher_temp: float = 0.04
    center_momentum: float = 0.9
    dino_weight: float = 0.5
    jepa_weight: float = 1.0
    # Auxiliary VirTues-style masked marker reconstruction
    mask_ratio: float = 0.30
    mae_weight: float = 0.5
    # Optional SVD weight initialization from teacher when dims/shapes allow
    svd_init_from_teacher: bool = False


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 16
    grad_accum_steps: int = 2
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.05
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    amp: bool = True
    seed: int = 42
    device: str = "auto"
    output_dir: str = "runs/default"
    log_every: int = 10


@dataclass
class ExperimentConfig:
    name: str = "spatial_kd_exp"
    data: DataConfig = field(default_factory=DataConfig)
    student: ModelConfig = field(default_factory=ModelConfig)
    teacher: ModelConfig = field(
        default_factory=lambda: ModelConfig(d_model=384, depth=6, num_heads=6, mlp_ratio=4.0)
    )
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
