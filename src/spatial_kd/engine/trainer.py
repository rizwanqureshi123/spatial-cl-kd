"""Single-GPU training loop with AMP, gradient accumulation, EMA, and unified KD dispatch."""

from __future__ import annotations

from functools import partial
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from spatial_kd.config import ExperimentConfig
from spatial_kd.data.collate import collate_spatial_batch
from spatial_kd.data.dataset import build_datasets
from spatial_kd.distillation.losses import UnifiedDistillationObjective, masked_mae_loss
from spatial_kd.distillation.teacher_cache import (
    EMATeacher,
    OfflineTeacherCache,
    OnlineReferenceTeacherEnsemble,
)
from spatial_kd.eval.benchmarks import evaluate_foundation_model
from spatial_kd.models.backbone import SpatialKDBackbone


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_token_mask(
    marker_mask: torch.Tensor,
    num_spatial: int,
    mask_ratio: float,
) -> torch.Tensor:
    """Mix of block-channel masking and random patch-marker masking (VirTues style)."""
    bsz, m = marker_mask.shape
    device = marker_mask.device
    rand = torch.rand((bsz, m, num_spatial), device=device)
    tok_mask = (rand < mask_ratio) & marker_mask.unsqueeze(-1)
    # Also mask 1 random marker channel completely per sample to train zero-shot imputation
    for i in range(bsz):
        valid = torch.where(marker_mask[i])[0]
        if valid.numel() >= 3:
            chosen = valid[torch.randint(0, valid.numel(), (1,), device=device)]
            tok_mask[i, chosen, :] = True
    return tok_mask


def pretrain_reference_teacher(
    cfg: ExperimentConfig,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 4,
) -> SpatialKDBackbone:
    """Train a larger VirTues-like reference teacher when no external pretrained weights exist.

    In production on your 11 Pop!_OS datasets, replace this by pre-caching real frozen
    VirTues / UNI / specialist embeddings with `OfflineTeacherCache`.
    """
    teacher = SpatialKDBackbone(cfg.teacher, teacher_dims={}).to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    teacher.train()
    for _ in range(epochs):
        for batch in train_loader:
            images = batch["images"].to(device)
            marker_plm = batch["marker_plm"].to(device)
            marker_mask = batch["marker_mask"].to(device)
            tok_mask = sample_token_mask(marker_mask, teacher.tokenizer.num_spatial_tokens, 0.30)
            out = teacher(images, marker_plm, marker_mask, token_mask=tok_mask)
            target_patches = teacher.tokenizer.patchify(images)
            loss = masked_mae_loss(out["recon_patches"], target_patches, tok_mask, marker_mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def train_experiment(
    cfg: ExperimentConfig,
    shared_reference_teacher: SpatialKDBackbone | None = None,
) -> dict[str, Any]:
    """Train and evaluate a single SpatialKD-FM configuration on one GPU/CPU."""
    set_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    out_dir = Path(cfg.train.output_dir) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_dir / "config.json")

    teacher_cache = (
        OfflineTeacherCache(cfg.distillation.teacher_cache_dir)
        if cfg.distillation.teacher_cache_dir
        else None
    )

    _, train_ds, val_id_ds, test_ldo_ds = build_datasets(
        cfg.data,
        plm_dim=cfg.student.plm_dim,
        seed=cfg.train.seed,
        teacher_cache=teacher_cache,
    )

    collate_train = partial(collate_spatial_batch, max_markers=cfg.data.max_markers_per_step)
    collate_eval = partial(collate_spatial_batch, max_markers=None)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_train,
        drop_last=len(train_ds) >= cfg.train.batch_size,
    )
    val_id_loader = DataLoader(
        val_id_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_eval,
    )
    test_ldo_loader = DataLoader(
        test_ldo_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        collate_fn=collate_eval,
    )

    # Ensure primary teacher dim matches teacher backbone d_model when using online teacher
    teacher_dims = dict(cfg.distillation.teacher_dims)
    if teacher_cache is None and "virtues" in teacher_dims:
        teacher_dims["virtues"] = cfg.teacher.d_model

    student = SpatialKDBackbone(
        cfg.student,
        teacher_dims=teacher_dims,
        num_prototypes=cfg.distillation.num_prototypes,
    ).to(device)

    needs_external_teacher = cfg.distillation.kd_mode in (
        "compression",
        "multi_teacher",
        "low_rank_kd",
        "hybrid_low_rank",
    )
    needs_ema = cfg.distillation.kd_mode in ("self_distill", "hybrid_low_rank")

    online_teacher: OnlineReferenceTeacherEnsemble | None = None
    if needs_external_teacher and teacher_cache is None:
        ref = shared_reference_teacher
        if ref is None:
            ref = pretrain_reference_teacher(cfg, train_loader, device, epochs=max(2, cfg.train.epochs // 2))
        else:
            ref = ref.to(device)
        online_teacher = OnlineReferenceTeacherEnsemble(ref, teacher_dims=teacher_dims).to(device)

    ema_teacher = (
        EMATeacher(student, momentum=cfg.distillation.ema_momentum).to(device)
        if needs_ema
        else None
    )

    criterion = UnifiedDistillationObjective(cfg.distillation).to(device)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )

    total_steps = max(1, cfg.train.epochs * max(1, len(train_loader) // cfg.train.grad_accum_steps))
    warmup_steps = max(1, int(total_steps * cfg.train.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        min_ratio = cfg.train.min_lr / max(cfg.train.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_amp = cfg.train.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_grad_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_grad_scaler else None
    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    history: list[dict[str, float]] = []
    global_step = 0

    for epoch in range(cfg.train.epochs):
        student.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_losses: dict[str, list[float]] = {}

        for step_idx, batch in enumerate(train_loader):
            images = batch["images"].to(device)
            marker_plm = batch["marker_plm"].to(device)
            marker_mask = batch["marker_mask"].to(device)

            token_mask = sample_token_mask(
                marker_mask,
                student.tokenizer.num_spatial_tokens,
                cfg.distillation.mask_ratio,
            )
            target_patches = student.tokenizer.patchify(images)

            teacher_targets = None
            teacher_present = None
            if "teacher_targets" in batch:
                teacher_targets = {k: v.to(device) for k, v in batch["teacher_targets"].items()}
                teacher_present = {k: v.to(device) for k, v in batch["teacher_present"].items()}
            elif online_teacher is not None:
                teacher_targets, teacher_present = online_teacher(images, marker_plm, marker_mask)

            ema_out = None
            if ema_teacher is not None:
                with torch.no_grad():
                    ema_out = ema_teacher.model(images, marker_plm, marker_mask, token_mask=None)

            with torch.amp.autocast(device_type=autocast_device, dtype=amp_dtype, enabled=use_amp):
                student_out = student(images, marker_plm, marker_mask, token_mask=token_mask)
                loss, logs = criterion(
                    student_out=student_out,
                    target_patches=target_patches,
                    marker_plm=marker_plm,
                    marker_mask=marker_mask,
                    token_mask=token_mask,
                    teacher_targets=teacher_targets,
                    teacher_present=teacher_present,
                    ema_teacher_out=ema_out,
                )
                scaled_loss = loss / cfg.train.grad_accum_steps

            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            for k, v in logs.items():
                epoch_losses.setdefault(k, []).append(v)

            is_update_step = ((step_idx + 1) % cfg.train.grad_accum_steps == 0) or (
                step_idx + 1 == len(train_loader)
            )
            if is_update_step:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.train.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.train.max_grad_norm)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if ema_teacher is not None:
                    # Cosine ramp of EMA momentum from base -> 0.9999
                    progress = min(1.0, global_step / max(1, total_steps))
                    mom = 1.0 - (1.0 - cfg.distillation.ema_momentum) * (
                        0.5 * (1.0 + math.cos(math.pi * progress))
                    )
                    ema_teacher.update(student, momentum=mom)

        epoch_summary = {"epoch": float(epoch + 1)}
        for k, vals in epoch_losses.items():
            epoch_summary[k] = float(np.mean(vals))
        history.append(epoch_summary)

    # Full benchmark evaluation (ID + Leave-Dataset-Out); gracefully handle missing splits
    eval_id_loader = val_id_loader if len(val_id_ds) > 0 else train_loader
    eval_ldo_loader = test_ldo_loader if len(test_ldo_ds) > 0 else eval_id_loader
    metrics = evaluate_foundation_model(
        model=student,
        train_loader=train_loader,
        val_id_loader=eval_id_loader,
        test_ldo_loader=eval_ldo_loader,
        device=device,
    )

    torch.save(
        {
            "student_state_dict": student.state_dict(),
            "config": cfg.to_dict(),
            "metrics": metrics,
        },
        out_dir / "checkpoint.pt",
    )

    report = {
        "name": cfg.name,
        "kd_mode": cfg.distillation.kd_mode,
        "low_rank_backbone": cfg.student.low_rank_backbone,
        "kd_rank": cfg.distillation.kd_rank,
        "metrics": metrics,
        "history": history,
    }
    with (out_dir / "report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
