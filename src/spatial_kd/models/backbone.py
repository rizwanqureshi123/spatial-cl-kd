"""SpatialKDBackbone: Multi-scale factorized spatial proteomics foundation model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from spatial_kd.config import ModelConfig
from spatial_kd.models.tokenizer import PanelAgnosticTokenizer
from spatial_kd.models.transformer import FactorizedSpatialMarkerBlock


class AttentionPool1D(nn.Module):
    """Learned gated attention pooling over a sequence dimension with optional validity mask."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: [..., L, D], mask: optional bool [..., L] -> [..., D]."""
        logits = self.score(x).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e4)
        weights = torch.softmax(logits, dim=-1)
        return torch.sum(x * weights.unsqueeze(-1), dim=-2)


class SpatialKDBackbone(nn.Module):
    """Unified VirTues-inspired spatial proteomics encoder + multi-paradigm KD heads."""

    def __init__(
        self,
        cfg: ModelConfig,
        teacher_dims: dict[str, int] | None = None,
        num_prototypes: int = 256,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = PanelAgnosticTokenizer(
            image_size=cfg.image_size,
            patch_size=cfg.patch_size,
            plm_dim=cfg.plm_dim,
            d_model=cfg.d_model,
        )

        self.blocks = nn.ModuleList(
            [
                FactorizedSpatialMarkerBlock(
                    d_model=cfg.d_model,
                    num_heads=cfg.num_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                    low_rank=cfg.low_rank_backbone,
                    rank_ratio=cfg.backbone_rank_ratio,
                    grad_checkpointing=cfg.grad_checkpointing,
                )
                for _ in range(cfg.depth)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)

        # Multi-scale biological readouts
        self.marker_to_spatial_pool = AttentionPool1D(cfg.d_model)  # [B, S, M, D] -> [B, S, D]
        self.spatial_to_tissue_pool = AttentionPool1D(cfg.d_model)  # [B, S, D] -> [B, D]

        # VirTues-style masked patch-marker reconstruction decoder
        patch_pixels = cfg.patch_size * cfg.patch_size
        self.mae_decoder = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, patch_pixels),
        )

        # Cross-modal alignment head (student marker space -> ESM-2 PLM space)
        self.marker_to_plm_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.plm_dim),
        )

        # Self-distillation heads (DINOv2 prototype head + I-JEPA latent predictor)
        self.dino_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, num_prototypes, bias=False),
        )
        self.jepa_predictor = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        # Per-teacher lightweight adaptor heads (AM-RADIO / Compression / Low-Rank KD)
        self.teacher_adaptors = nn.ModuleDict()
        for t_name, t_dim in (teacher_dims or {}).items():
            self.teacher_adaptors[t_name] = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, t_dim),
            )

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        images: torch.Tensor,
        marker_plm: torch.Tensor,
        marker_mask: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Forward pass returning multi-scale embeddings and auxiliary predictions."""
        tokens, marker_sem = self.tokenizer(images, marker_plm, token_mask=token_mask)
        for blk in self.blocks:
            tokens = blk(tokens, marker_mask)
        tokens = self.final_norm(tokens)  # [B, M, S, D]

        # Spatial/cell-patch level readout: pool across valid markers per spatial coordinate
        bsz, m, s, d = tokens.shape
        tok_s_m = tokens.permute(0, 2, 1, 3)  # [B, S, M, D]
        m_mask_s = marker_mask.unsqueeze(1).expand(bsz, s, m)
        spatial_tokens = self.marker_to_spatial_pool(tok_s_m, mask=m_mask_s)  # [B, S, D]

        # Marker-level readout: mean over spatial patches [B, M, D]
        marker_tokens = tokens.mean(dim=2)

        # Tissue/FOV-level readout: attention pool over spatial patches [B, D]
        tissue_embed = self.spatial_to_tissue_pool(spatial_tokens)

        recon_patches = self.mae_decoder(tokens)  # [B, M, S, P*P]
        plm_pred = self.marker_to_plm_head(marker_tokens)  # [B, M, plm_dim]
        dino_logits = self.dino_head(tissue_embed)  # [B, num_prototypes]
        jepa_pred = self.jepa_predictor(tokens)  # [B, M, S, D]

        adapted_tissue = {
            name: head(tissue_embed) for name, head in self.teacher_adaptors.items()
        }
        adapted_spatial = {
            name: head(spatial_tokens) for name, head in self.teacher_adaptors.items()
        }

        return {
            "tokens": tokens,
            "spatial_tokens": spatial_tokens,
            "marker_tokens": marker_tokens,
            "marker_sem": marker_sem,
            "tissue_embed": tissue_embed,
            "recon_patches": recon_patches,
            "plm_pred": plm_pred,
            "dino_logits": dino_logits,
            "jepa_pred": jepa_pred,
            "adapted_tissue": adapted_tissue,
            "adapted_spatial": adapted_spatial,
        }
