"""VirTues-inspired panel-agnostic multi-channel spatial patch tokenizer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def build_2d_sincos_pos_embed(grid_h: int, grid_w: int, d_model: int) -> torch.Tensor:
    """Create fixed 2D sinusoidal positional embeddings of shape [grid_h * grid_w, d_model]."""
    assert d_model % 4 == 0, f"d_model ({d_model}) must be divisible by 4 for 2D sincos embeddings."
    quarter = d_model // 4
    omega = torch.exp(
        -math.log(10000.0) * torch.arange(quarter, dtype=torch.float32) / max(quarter, 1)
    )
    yy, xx = torch.meshgrid(
        torch.arange(grid_h, dtype=torch.float32),
        torch.arange(grid_w, dtype=torch.float32),
        indexing="ij",
    )
    out_y = yy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = xx.reshape(-1, 1) * omega.unsqueeze(0)
    emb = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return emb


class PanelAgnosticTokenizer(nn.Module):
    """Tokenizes arbitrary [B, M, H, W] multiplexed tissue images into [B, M, S, D].

    Each marker channel is tokenized independently with a shared spatial Conv2D patchifier
    and fused with its precomputed ESM-2 protein semantic vector and 2D spatial position.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 8,
        plm_dim: int = 640,
        d_model: int = 192,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size}).")
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_spatial_tokens = self.grid_size * self.grid_size
        self.d_model = d_model

        # Channel-agnostic spatial patch encoder (handles arbitrary marker count M)
        self.patch_embed = nn.Conv2d(
            in_channels=1,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )

        # Semantic protein language model (ESM-2) conditioning projector
        self.plm_proj = nn.Sequential(
            nn.LayerNorm(plm_dim),
            nn.Linear(plm_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Learnable mask token for MAE / I-JEPA masked modeling
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)

        pos = build_2d_sincos_pos_embed(self.grid_size, self.grid_size, d_model)
        self.register_buffer("spatial_pos_embed", pos.view(1, 1, self.num_spatial_tokens, d_model))

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        """Convert images [B, M, H, W] -> raw patch pixels [B, M, S, P*P]."""
        bsz, m, h, w = images.shape
        p = self.patch_size
        gh, gw = h // p, w // p
        x = images.reshape(bsz, m, gh, p, gw, p).permute(0, 1, 2, 4, 3, 5)
        return x.reshape(bsz, m, gh * gw, p * p)

    def forward(
        self,
        images: torch.Tensor,
        marker_plm: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode multiplexed images + ESM-2 marker embeddings into 3D token grid.

        Args:
            images: [B, M, H, W]
            marker_plm: [B, M, plm_dim]
            token_mask: Optional bool mask [B, M, S] where True indicates masked tokens.

        Returns:
            tokens: [B, M, S, D]
            marker_sem: [B, M, D] projected ESM-2 semantic tokens
        """
        bsz, m, h, w = images.shape
        flat = images.reshape(bsz * m, 1, h, w)
        # [B*M, D, gh, gw] -> [B, M, S, D]
        x = self.patch_embed(flat).flatten(2).transpose(1, 2)
        x = x.reshape(bsz, m, -1, self.d_model)

        if token_mask is not None:
            mask_tok = self.mask_token.expand_as(x)
            x = torch.where(token_mask.unsqueeze(-1), mask_tok, x)

        marker_sem = self.plm_proj(marker_plm)  # [B, M, D]
        tokens = x + marker_sem.unsqueeze(2) + self.spatial_pos_embed[:, :, : x.shape[2], :]
        return tokens, marker_sem
