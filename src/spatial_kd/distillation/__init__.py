"""Knowledge distillation losses, offline teacher caching, and EMA helpers."""

from spatial_kd.distillation.losses import (
    CompressionKDLoss,
    CrossModalTransferLoss,
    LowRankSubspaceKDLoss,
    MultiTeacherRadioLoss,
    SelfDistillationLoss,
    UnifiedDistillationObjective,
    effective_rank,
    masked_mae_loss,
)
from spatial_kd.distillation.teacher_cache import EMATeacher, OfflineTeacherCache

__all__ = [
    "CompressionKDLoss",
    "CrossModalTransferLoss",
    "EMATeacher",
    "LowRankSubspaceKDLoss",
    "MultiTeacherRadioLoss",
    "OfflineTeacherCache",
    "SelfDistillationLoss",
    "UnifiedDistillationObjective",
    "effective_rank",
    "masked_mae_loss",
]
