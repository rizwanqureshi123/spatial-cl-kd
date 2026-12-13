"""End-to-end smoke tests for SpatialKD-FM across all 7 distillation modes."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_config_and_vocab_canonicalization() -> None:
    from spatial_kd.config import ExperimentConfig
    from spatial_kd.data.marker_vocab import canonicalize_marker

    assert canonicalize_marker("Pan-CK") == "PANCK"
    assert canonicalize_marker("PD-L1 (150Nd)") == "PDL1"
    assert canonicalize_marker("alpha-SMA_141Pr") == "SMA"
    assert canonicalize_marker("Ki-67") == "KI67"

    cfg = ExperimentConfig()
    assert cfg.distillation.kd_mode == "low_rank_kd"


def test_low_rank_svd_init_and_all_kd_modes(tmp_path: Path) -> None:
    import pytest

    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from spatial_kd.config import (
        DataConfig,
        DistillationConfig,
        ExperimentConfig,
        ModelConfig,
        TrainConfig,
    )
    from spatial_kd.engine.trainer import train_experiment
    from spatial_kd.models.low_rank import LowRankLinear, svd_init_low_rank_from_linear

    # 1. Verify LowRankLinear SVD initialization recovers low-rank weight accurately
    teacher_lin = nn.Linear(64, 64)
    with torch.no_grad():
        u = torch.randn(64, 8)
        v = torch.randn(8, 64)
        teacher_lin.weight.copy_(u @ v)
    lr_layer = LowRankLinear(64, 64, rank=8)
    energy = svd_init_low_rank_from_linear(lr_layer, teacher_lin)
    assert energy > 0.99
    x = torch.randn(4, 64)
    assert torch.allclose(lr_layer(x), teacher_lin(x), atol=1e-4)

    # 2. Smoke-test every KD mode on 11-cohort synthetic spatial proteomics data
    modes = [
        "baseline_mae",
        "compression",
        "multi_teacher",
        "cross_modal",
        "self_distill",
        "low_rank_kd",
        "hybrid_low_rank",
    ]
    for mode in modes:
        cfg = ExperimentConfig(
            name=f"smoke_{mode}",
            data=DataConfig(
                use_synthetic=True,
                num_cohorts=5,
                ldo_cohorts=1,
                samples_per_cohort=8,
                image_size=16,
                patch_size=8,
                max_markers_per_step=8,
            ),
            student=ModelConfig(
                image_size=16,
                patch_size=8,
                plm_dim=64,
                d_model=32,
                depth=2,
                num_heads=4,
                low_rank_backbone=(mode in ("low_rank_kd", "hybrid_low_rank")),
            ),
            teacher=ModelConfig(
                image_size=16,
                patch_size=8,
                plm_dim=64,
                d_model=64,
                depth=2,
                num_heads=4,
            ),
            distillation=DistillationConfig(
                kd_mode=mode,
                kd_rank=16,
                teacher_dims={"virtues": 64, "pathology": 32, "cohort_specialist": 32},
                num_prototypes=32,
            ),
            train=TrainConfig(
                epochs=1,
                batch_size=8,
                grad_accum_steps=1,
                amp=False,
                output_dir=str(tmp_path),
            ),
        )
        report = train_experiment(cfg)
        assert "composite_score" in report["metrics"]
        assert (tmp_path / f"smoke_{mode}" / "checkpoint.pt").exists()
