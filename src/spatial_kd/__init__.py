"""SpatialCL-KD: Continual Low-Rank Knowledge Distillation for Spatial Proteomics Foundation Models."""

from spatial_kd.config import (
    DataConfig,
    DistillationConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)

__version__ = "0.2.0"

__all__ = [
    "DataConfig",
    "DistillationConfig",
    "ExperimentConfig",
    "ModelConfig",
    "SpatialCLKDPipeline",
    "TrainConfig",
    "__version__",
]


def __getattr__(name: str):
    if name == "SpatialCLKDPipeline":
        from spatial_kd.api import SpatialCLKDPipeline

        return SpatialCLKDPipeline
    raise AttributeError(f"module 'spatial_kd' has no attribute {name!r}")
