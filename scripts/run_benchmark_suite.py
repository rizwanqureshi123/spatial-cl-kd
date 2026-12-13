#!/usr/bin/env python3
"""Run all distillation paradigms + low-rank sweeps and rank them apples-to-apples."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.config import (
    DataConfig,
    DistillationConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from spatial_kd.data.collate import collate_spatial_batch
from spatial_kd.data.dataset import build_datasets
from spatial_kd.engine.trainer import (
    pretrain_reference_teacher,
    resolve_device,
    set_seed,
    train_experiment,
)


def format_leaderboard(reports: list[dict[str, Any]]) -> str:
    ranked = sorted(reports, key=lambda r: r["metrics"]["composite_score"], reverse=True)
    lines = [
        "# SpatialKD-FM Distillation Benchmark Leaderboard",
        "",
        "| Rank | Experiment | KD Mode | LR Backbone | KD Rank | Params (M) | LDO F1 | ID F1 | LDO Imp r | Batch Int | Eff Rank | Composite |",
        "| ---: | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, rep in enumerate(ranked, start=1):
        m = rep["metrics"]
        lines.append(
            f"| {rank} | `{rep['name']}` | `{rep['kd_mode']}` | "
            f"{'Yes' if rep['low_rank_backbone'] else 'No'} | {rep['kd_rank']} | "
            f"{m['params_m']:.2f} | {m['ldo_linear_f1']:.3f} | {m['id_linear_f1']:.3f} | "
            f"{m['ldo_imputation_r']:.3f} | {m['batch_integration']:.3f} | "
            f"{m['eff_rank_ldo']:.1f} | **{m['composite_score']:.4f}** |"
        )
    winner = ranked[0]
    lines.extend(
        [
            "",
            f"**Recommended Winner:** `{winner['name']}` (`{winner['kd_mode']}`, "
            f"composite={winner['metrics']['composite_score']:.4f}, "
            f"LDO Macro-F1={winner['metrics']['ldo_linear_f1']:.3f}, "
            f"Params={winner['metrics']['params_m']:.2f}M).",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark all KD modes and rank the winner.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs/benchmark_all_methods.json"),
        help="Benchmark suite JSON config.",
    )
    parser.add_argument("--manifest", type=str, default=None, help="Override with real Pop!_OS datasets_manifest.json.")
    parser.add_argument("--teacher-cache", type=str, default=None, help="Optional offline FP16 teacher cache directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for fast dry runs.")
    parser.add_argument("--image-size", type=int, default=None, help="Optional patch image size override (e.g., 64).")
    parser.add_argument("--patch-size", type=int, default=None, help="Optional tokenizer patch size override (e.g., 8).")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        suite = json.load(f)

    seed = int(suite.get("seed", 42))
    set_seed(seed)
    device = resolve_device("auto")

    d_cfg = DataConfig(**suite["data"])
    if args.manifest is not None:
        d_cfg.manifest_path = args.manifest
        d_cfg.use_synthetic = False
    if args.image_size is not None:
        d_cfg.image_size = args.image_size
    if args.patch_size is not None:
        d_cfg.patch_size = args.patch_size

    t_cfg_dict = dict(suite["training"])
    if args.epochs is not None:
        t_cfg_dict["epochs"] = args.epochs
    out_dir = Path(suite.get("output_dir", "runs/benchmark_all_methods"))
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher_model_cfg = ModelConfig(
        image_size=d_cfg.image_size,
        patch_size=d_cfg.patch_size,
        **suite["teacher_base"],
    )

    # Pretrain one shared frozen reference teacher when offline cache is not provided
    shared_teacher = None
    if args.teacher_cache is None:
        print(f"Pretraining shared reference teacher on {device} for apples-to-apples KD comparison...")
        _, train_ds, _, _ = build_datasets(d_cfg, plm_dim=teacher_model_cfg.plm_dim, seed=seed)
        loader = DataLoader(
            train_ds,
            batch_size=t_cfg_dict["batch_size"],
            shuffle=True,
            collate_fn=partial(collate_spatial_batch, max_markers=d_cfg.max_markers_per_step),
        )
        ref_exp = ExperimentConfig(
            data=d_cfg,
            teacher=teacher_model_cfg,
            train=TrainConfig(lr=t_cfg_dict["lr"], weight_decay=t_cfg_dict["weight_decay"]),
        )
        shared_teacher = pretrain_reference_teacher(
            ref_exp,
            loader,
            device=device,
            epochs=max(2, t_cfg_dict["epochs"] // 2),
        )

    reports: list[dict[str, Any]] = []
    for exp_spec in suite["experiments"]:
        print(f"\n=== Running {exp_spec['name']} (mode={exp_spec['kd_mode']}) ===")
        student_cfg = ModelConfig(
            image_size=d_cfg.image_size,
            patch_size=d_cfg.patch_size,
            low_rank_backbone=bool(exp_spec.get("low_rank_backbone", False)),
            backbone_rank_ratio=float(exp_spec.get("backbone_rank_ratio", 0.5)),
            grad_checkpointing=bool(t_cfg_dict.get("grad_checkpointing", False)),
            **suite["student_base"],
        )
        kd_cfg = DistillationConfig(
            kd_mode=exp_spec["kd_mode"],
            kd_rank=int(exp_spec.get("kd_rank", 64)),
            teacher_cache_dir=args.teacher_cache,
        )
        train_cfg = TrainConfig(
            epochs=int(t_cfg_dict["epochs"]),
            batch_size=int(t_cfg_dict["batch_size"]),
            grad_accum_steps=int(t_cfg_dict.get("grad_accum_steps", 1)),
            lr=float(t_cfg_dict["lr"]),
            weight_decay=float(t_cfg_dict.get("weight_decay", 0.05)),
            amp=bool(t_cfg_dict.get("amp", True)),
            seed=seed,
            output_dir=str(out_dir),
        )
        exp_cfg = ExperimentConfig(
            name=exp_spec["name"],
            data=d_cfg,
            student=student_cfg,
            teacher=teacher_model_cfg,
            distillation=kd_cfg,
            train=train_cfg,
        )
        report = train_experiment(exp_cfg, shared_reference_teacher=shared_teacher)
        reports.append(report)
        m = report["metrics"]
        print(
            f"Done {exp_spec['name']}: LDO_F1={m['ldo_linear_f1']:.3f} | "
            f"LDO_Imp_r={m['ldo_imputation_r']:.3f} | BatchInt={m['batch_integration']:.3f} | "
            f"Composite={m['composite_score']:.4f}"
        )

    leaderboard_md = format_leaderboard(reports)
    (out_dir / "leaderboard.md").write_text(leaderboard_md, encoding="utf-8")
    with (out_dir / "all_reports.json").open("w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)

    print("\n" + leaderboard_md)
    print(f"Saved full leaderboard to {out_dir / 'leaderboard.md'}")


if __name__ == "__main__":
    main()
