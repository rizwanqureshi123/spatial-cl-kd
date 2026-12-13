"""Unified knowledge distillation objectives for SpatialKD-FM.

Implements all 7 benchmarked regimes:
  1. baseline_mae      - Pure VirTues-style masked marker reconstruction (no KD)
  2. compression       - Single-teacher full-rank hidden/spatial feature KD
  3. multi_teacher     - AM-RADIO multi-teacher agglomeration with per-teacher LayerNorm
  4. cross_modal       - ESM-2 protein language model InfoNCE + relational Gram alignment
  5. self_distill      - DINOv2 centered prototypes + I-JEPA masked latent prediction
  6. low_rank_kd       - Truncated-SVD top-r principal subspace + low-rank Gram KD
  7. hybrid_low_rank   - Multi-teacher Low-Rank SVD KD + Cross-Modal + EMA Self-Distillation
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spatial_kd.config import DistillationConfig


def masked_mae_loss(
    recon_patches: torch.Tensor,
    target_patches: torch.Tensor,
    token_mask: torch.Tensor,
    marker_mask: torch.Tensor,
) -> torch.Tensor:
    """MSE loss computed strictly on masked & valid (marker, spatial_patch) entries."""
    active = token_mask & marker_mask.unsqueeze(-1)  # [B, M, S]
    if active.sum() == 0:
        return recon_patches.sum() * 0.0
    diff = (recon_patches - target_patches) ** 2
    per_tok = diff.mean(dim=-1)  # [B, M, S]
    return per_tok[active].mean()


@torch.no_grad()
def effective_rank(features: torch.Tensor) -> float:
    """Roy-Vetterli effective rank exp(H(p)) to diagnose representation collapse."""
    x = features.detach().float()
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.shape[0] < 2:
        return 1.0
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s / (s.sum() + 1e-12)
    p = p.clamp_min(1e-12)
    ent = -(p * torch.log(p)).sum()
    return float(torch.exp(ent).item())


class CompressionKDLoss(nn.Module):
    """Single-teacher full-rank feature distillation (Cosine + Smooth-L1)."""

    def __init__(self, cosine_weight: float = 1.0, smooth_l1_weight: float = 0.5) -> None:
        super().__init__()
        self.cosine_weight = cosine_weight
        self.smooth_l1_weight = smooth_l1_weight

    def forward(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        t = F.layer_norm(teacher_feat.detach().float(), (teacher_feat.shape[-1],))
        s = F.layer_norm(student_feat.float(), (student_feat.shape[-1],))
        cos_loss = (1.0 - F.cosine_similarity(s, t, dim=-1)).mean()
        l1_loss = F.smooth_l1_loss(s, t)
        return self.cosine_weight * cos_loss + self.smooth_l1_weight * l1_loss


class MultiTeacherRadioLoss(nn.Module):
    """AM-RADIO-style multi-teacher agglomeration supporting partial teacher availability."""

    def __init__(
        self,
        teacher_weights: dict[str, float],
        cosine_weight: float = 1.0,
        smooth_l1_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.teacher_weights = teacher_weights
        self.pair_loss = CompressionKDLoss(cosine_weight=cosine_weight, smooth_l1_weight=smooth_l1_weight)

    def forward(
        self,
        adapted_student: dict[str, torch.Tensor],
        teacher_targets: dict[str, torch.Tensor],
        teacher_present: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        total = None
        logs: dict[str, float] = {}
        weight_sum = 0.0

        for name, t_feat in teacher_targets.items():
            if name not in adapted_student:
                continue
            s_feat = adapted_student[name]
            if teacher_present is not None and name in teacher_present:
                valid = teacher_present[name].bool()
                if valid.sum() == 0:
                    continue
                s_feat = s_feat[valid]
                t_feat = t_feat[valid]

            loss_k = self.pair_loss(s_feat, t_feat)
            w_k = float(self.teacher_weights.get(name, 1.0))
            total = w_k * loss_k if total is None else total + w_k * loss_k
            weight_sum += w_k
            logs[f"radio_{name}"] = float(loss_k.detach().item())

        if total is None:
            ref = next(iter(adapted_student.values()))
            return ref.sum() * 0.0, logs
        return total / max(weight_sum, 1e-6), logs


class CrossModalTransferLoss(nn.Module):
    """Distills ESM-2 protein language model semantic geometry into marker representations."""

    def __init__(
        self,
        temperature: float = 0.1,
        nce_weight: float = 0.5,
        rel_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.nce_weight = nce_weight
        self.rel_weight = rel_weight

    def forward(
        self,
        plm_pred: torch.Tensor,
        marker_plm: torch.Tensor,
        marker_mask: torch.Tensor,
    ) -> torch.Tensor:
        """plm_pred: [B, M, D_plm], marker_plm: [B, M, D_plm], marker_mask: [B, M]."""
        valid = marker_mask.bool()
        if valid.sum() < 2:
            return plm_pred.sum() * 0.0

        s = F.normalize(plm_pred[valid].float(), dim=-1)
        t = F.normalize(marker_plm[valid].detach().float(), dim=-1)

        # 1. Symmetric InfoNCE across valid markers in batch
        logits = (s @ t.T) / self.temperature
        labels = torch.arange(s.shape[0], device=s.device)
        nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

        # 2. Relational co-similarity (Gram matrix) alignment
        gram_s = s @ s.T
        gram_t = t @ t.T
        rel = F.mse_loss(gram_s, gram_t)

        return self.nce_weight * nce + self.rel_weight * rel


class SelfDistillationLoss(nn.Module):
    """DINOv2 centered prototype cross-entropy + I-JEPA masked latent prediction."""

    def __init__(
        self,
        num_prototypes: int = 256,
        student_temp: float = 0.1,
        teacher_temp: float = 0.04,
        center_momentum: float = 0.9,
        dino_weight: float = 0.5,
        jepa_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.dino_weight = dino_weight
        self.jepa_weight = jepa_weight
        self.register_buffer("center", torch.zeros(1, num_prototypes))

    def forward(
        self,
        student_dino_logits: torch.Tensor,
        teacher_dino_logits: torch.Tensor,
        student_jepa_pred: torch.Tensor,
        teacher_tokens: torch.Tensor,
        token_mask: torch.Tensor,
        marker_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # 1. DINOv2 centered sharpened prototype loss
        t_logits = teacher_dino_logits.detach().float()
        t_probs = F.softmax((t_logits - self.center.to(t_logits.device)) / self.teacher_temp, dim=-1)
        s_log_probs = F.log_softmax(student_dino_logits.float() / self.student_temp, dim=-1)
        dino_loss = -(t_probs * s_log_probs).sum(dim=-1).mean()

        if self.training:
            with torch.no_grad():
                batch_center = t_logits.mean(dim=0, keepdim=True)
                self.center.mul_(self.center_momentum).add_(
                    batch_center.to(self.center.device) * (1.0 - self.center_momentum)
                )

        # 2. I-JEPA masked latent token prediction
        active = token_mask & marker_mask.unsqueeze(-1)
        if active.sum() > 0:
            s_lat = F.normalize(student_jepa_pred[active].float(), dim=-1)
            t_lat = F.normalize(teacher_tokens.detach()[active].float(), dim=-1)
            jepa_loss = (1.0 - (s_lat * t_lat).sum(dim=-1)).mean()
        else:
            jepa_loss = student_jepa_pred.sum() * 0.0

        total = self.dino_weight * dino_loss + self.jepa_weight * jepa_loss
        return total, {
            "self_dino": float(dino_loss.detach().item()),
            "self_jepa": float(jepa_loss.detach().item()),
        }


class LowRankSubspaceKDLoss(nn.Module):
    """Low-Rank Knowledge Distillation via Truncated-SVD Principal Subspace + Low-Rank Gram Alignment.

    Supports either fixed rank `rank` or energy-adaptive spectral cutoff (`energy_threshold`, e.g. 0.90),
    which automatically separates high-variance biological eigenmodes from high-rank platform batch noise.
    """

    def __init__(
        self,
        rank: int = 64,
        svd_weight: float = 1.0,
        gram_weight: float = 0.5,
        energy_threshold: float | None = None,
        min_rank: int = 8,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.svd_weight = svd_weight
        self.gram_weight = gram_weight
        self.energy_threshold = energy_threshold
        self.min_rank = min_rank

    def forward(
        self,
        student_feat: torch.Tensor,
        teacher_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """student_feat, teacher_feat: [N, D] or [B, S, D]."""
        s = student_feat.float().reshape(-1, student_feat.shape[-1])
        t = teacher_feat.detach().float().reshape(-1, teacher_feat.shape[-1])
        n, d = t.shape

        if n < 2:
            cos_loss = (1.0 - F.cosine_similarity(s, t, dim=-1)).mean()
            return cos_loss, {"lr_svd": float(cos_loss.detach().item()), "lr_gram": 0.0, "lr_rank": 1.0}

        # Normalize & center along sample dimension
        s_norm = F.layer_norm(s, (d,))
        t_norm = F.layer_norm(t, (d,))
        t_mean = t_norm.mean(dim=0, keepdim=True)
        s_centered = s_norm - s_norm.mean(dim=0, keepdim=True)
        t_centered = t_norm - t_mean

        # Compute teacher's top-r* right singular basis V_r (no gradients through SVD)
        with torch.no_grad():
            _, sing_vals, vh = torch.linalg.svd(t_centered, full_matrices=False)
            total_sq = (sing_vals**2).sum().clamp_min(1e-12)
            if self.energy_threshold is not None:
                cum_energy = torch.cumsum(sing_vals**2, dim=0) / total_sq
                r_auto = int(torch.searchsorted(cum_energy, self.energy_threshold).item()) + 1
                r = max(min(self.min_rank, sing_vals.shape[0]), min(r_auto, self.rank, sing_vals.shape[0]))
            else:
                r = min(self.rank, sing_vals.shape[0])
            v_r = vh[:r, :].T  # [D, r]
            weights_r = sing_vals[:r] / (sing_vals[:r].sum() + 1e-8)
            energy_kept = float(((sing_vals[:r] ** 2).sum() / total_sq).item())

        # 1. Singular-value weighted principal subspace matching
        proj_s = s_centered @ v_r  # [N, r]
        proj_t = t_centered @ v_r  # [N, r]
        scaled_diff = (proj_s - proj_t) * torch.sqrt(weights_r.unsqueeze(0) * float(r))
        svd_loss = (scaled_diff**2).mean()

        # 2. Low-rank relational Gram matrix alignment in the top-r* manifold
        q_s = F.normalize(proj_s, dim=-1)
        q_t = F.normalize(proj_t, dim=-1)
        gram_loss = F.mse_loss(q_s @ q_s.T, q_t @ q_t.T)

        total = self.svd_weight * svd_loss + self.gram_weight * gram_loss
        return total, {
            "lr_svd": float(svd_loss.detach().item()),
            "lr_gram": float(gram_loss.detach().item()),
            "lr_energy_kept": energy_kept,
            "lr_rank": float(r),
        }


class UnifiedDistillationObjective(nn.Module):
    """Dispatches cleanly across all 7 benchmarked distillation modes."""

    def __init__(self, cfg: DistillationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.comp_loss = CompressionKDLoss(
            cosine_weight=cfg.cosine_weight,
            smooth_l1_weight=cfg.smooth_l1_weight,
        )
        self.radio_loss = MultiTeacherRadioLoss(
            teacher_weights=cfg.teacher_weights,
            cosine_weight=cfg.cosine_weight,
            smooth_l1_weight=cfg.smooth_l1_weight,
        )
        self.cross_modal_loss = CrossModalTransferLoss(
            temperature=cfg.cross_modal_temp,
            nce_weight=cfg.cross_modal_nce_weight,
            rel_weight=cfg.cross_modal_rel_weight,
        )
        self.self_distill_loss = SelfDistillationLoss(
            num_prototypes=cfg.num_prototypes,
            student_temp=cfg.student_temp,
            teacher_temp=cfg.teacher_temp,
            center_momentum=cfg.center_momentum,
            dino_weight=cfg.dino_weight,
            jepa_weight=cfg.jepa_weight,
        )
        self.low_rank_loss = LowRankSubspaceKDLoss(
            rank=cfg.kd_rank,
            svd_weight=cfg.svd_weight,
            gram_weight=cfg.gram_weight,
        )

    def forward(
        self,
        student_out: dict[str, Any],
        target_patches: torch.Tensor,
        marker_plm: torch.Tensor,
        marker_mask: torch.Tensor,
        token_mask: torch.Tensor,
        teacher_targets: dict[str, torch.Tensor] | None = None,
        teacher_present: dict[str, torch.Tensor] | None = None,
        ema_teacher_out: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        mode = self.cfg.kd_mode
        logs: dict[str, float] = {}

        mae = masked_mae_loss(
            student_out["recon_patches"],
            target_patches,
            token_mask,
            marker_mask,
        )
        logs["mae"] = float(mae.detach().item())

        if mode == "baseline_mae":
            logs["total"] = float(mae.detach().item())
            return mae, logs

        total = self.cfg.mae_weight * mae

        if mode == "compression":
            assert teacher_targets is not None and len(teacher_targets) > 0, (
                "compression mode requires at least one teacher target."
            )
            primary_key = "virtues" if "virtues" in teacher_targets else next(iter(teacher_targets))
            kd = self.comp_loss(
                student_out["adapted_tissue"][primary_key],
                teacher_targets[primary_key],
            )
            total = total + kd
            logs["kd_compression"] = float(kd.detach().item())

        elif mode == "multi_teacher":
            assert teacher_targets is not None and len(teacher_targets) > 0, (
                "multi_teacher mode requires teacher_targets."
            )
            kd, rlogs = self.radio_loss(
                student_out["adapted_tissue"],
                teacher_targets,
                teacher_present=teacher_present,
            )
            total = total + kd
            logs.update(rlogs)

        elif mode == "cross_modal":
            xm = self.cross_modal_loss(student_out["plm_pred"], marker_plm, marker_mask)
            total = total + xm
            logs["kd_cross_modal"] = float(xm.detach().item())

        elif mode == "self_distill":
            assert ema_teacher_out is not None, "self_distill mode requires ema_teacher_out."
            sd, slogs = self.self_distill_loss(
                student_dino_logits=student_out["dino_logits"],
                teacher_dino_logits=ema_teacher_out["dino_logits"],
                student_jepa_pred=student_out["jepa_pred"],
                teacher_tokens=ema_teacher_out["tokens"],
                token_mask=token_mask,
                marker_mask=marker_mask,
            )
            total = total + sd
            logs.update(slogs)

        elif mode == "low_rank_kd":
            assert teacher_targets is not None and len(teacher_targets) > 0, (
                "low_rank_kd mode requires teacher_targets."
            )
            primary_key = "virtues" if "virtues" in teacher_targets else next(iter(teacher_targets))
            lr_kd, llogs = self.low_rank_loss(
                student_out["adapted_tissue"][primary_key],
                teacher_targets[primary_key],
            )
            total = total + lr_kd
            logs.update(llogs)

        elif mode == "hybrid_low_rank":
            # 1. Multi-teacher Low-Rank SVD subspace KD
            if teacher_targets:
                lr_accum = None
                w_sum = 0.0
                for t_name, t_feat in teacher_targets.items():
                    if t_name not in student_out["adapted_tissue"]:
                        continue
                    s_feat = student_out["adapted_tissue"][t_name]
                    if teacher_present is not None and t_name in teacher_present:
                        valid = teacher_present[t_name].bool()
                        if valid.sum() < 2:
                            continue
                        s_feat = s_feat[valid]
                        t_feat = t_feat[valid]
                    loss_k, llogs = self.low_rank_loss(s_feat, t_feat)
                    w_k = float(self.cfg.teacher_weights.get(t_name, 1.0))
                    lr_accum = w_k * loss_k if lr_accum is None else lr_accum + w_k * loss_k
                    w_sum += w_k
                    logs[f"hybrid_lr_{t_name}"] = float(loss_k.detach().item())
                if lr_accum is not None:
                    total = total + lr_accum / max(w_sum, 1e-6)

            # 2. Cross-modal ESM-2 alignment
            xm = self.cross_modal_loss(student_out["plm_pred"], marker_plm, marker_mask)
            total = total + 0.35 * xm
            logs["hybrid_xmodal"] = float(xm.detach().item())

            # 3. EMA self-distillation regularization
            if ema_teacher_out is not None:
                sd, slogs = self.self_distill_loss(
                    student_dino_logits=student_out["dino_logits"],
                    teacher_dino_logits=ema_teacher_out["dino_logits"],
                    student_jepa_pred=student_out["jepa_pred"],
                    teacher_tokens=ema_teacher_out["tokens"],
                    token_mask=token_mask,
                    marker_mask=marker_mask,
                )
                total = total + 0.35 * sd
                logs.update({f"hybrid_{k}": v for k, v in slogs.items()})
        else:
            raise ValueError(f"Unknown kd_mode: {mode}")

        logs["total"] = float(total.detach().item())
        logs["eff_rank"] = effective_rank(student_out["tissue_embed"])
        return total, logs
