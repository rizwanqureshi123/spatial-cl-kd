#!/usr/bin/env python3
"""Train a single SpatialKD-FM distillation experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.config import (
    DataConfig,
    DistillationConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from spatial_kd.engine.trainer import train_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpatialKD-FM with a chosen distillation mode.")
    parser.add_argument(
        "--kd-mode",
        type=str,
        default="low_rank_kd",
        choices=[
            "baseline_mae",
            "compression",
            "multi_teacher",
            "cross_modal",
            "self_distill",
            "low_rank_kd",
            "hybrid_low_rank",
        ],
    )
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None, help="Path to datasets_manifest.json (uses synthetic if omitted).")
    parser.add_argument("--teacher-cache", type=str, default=None, help="Offline FP16 teacher cache directory.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--kd-rank", type=int, default=64)
    parser.add_argument("--low-rank-backbone", action="store_true")
    parser.add_argument("--backbone-rank-ratio", type=float, default=0.5)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--output-dir", type=str, default="runs/single")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    exp_name = args.name or f"{args.kd_mode}_r{args.kd_rank}"
    cfg = ExperimentConfig(
        name=exp_name,
        data=DataConfig(
            manifest_path=args.manifest,
            use_synthetic=args.manifest is None,
            image_size=args.image_size,
            patch_size=args.patch_size,
        ),
        student=ModelConfig(
            image_size=args.image_size,
            patch_size=args.patch_size,
            d_model=args.d_model,
            depth=args.depth,
            num_heads=args.num_heads,
            low_rank_backbone=args.low_rank_backbone,
            backbone_rank_ratio=args.backbone_rank_ratio,
            grad_checkpointing=args.grad_checkpointing,
        ),
        teacher=ModelConfig(
            image_size=args.image_size,
            patch_size=args.patch_size,
            d_model=max(args.d_model * 2, 384),
            depth=max(args.depth + 2, 6),
            num_heads=args.num_heads,
            mlp_ratio=4.0,
        ),
        distillation=DistillationConfig(
            kd_mode=args.kd_mode,
            kd_rank=args.kd_rank,
            teacher_cache_dir=args.teacher_cache,
        ),
        train=TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            output_dir=args.output_dir,
        ),
    )

    report = train_experiment(cfg)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
