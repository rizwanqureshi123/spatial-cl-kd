"""Factorized Spatial + Marker Transformer blocks with optional Low-Rank projections."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from spatial_kd.models.low_rank import make_linear


class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention with optional low-rank QKV/Out projections."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        low_rank: bool = False,
        rank_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.q_proj = make_linear(d_model, d_model, low_rank=low_rank, rank_ratio=rank_ratio)
        self.k_proj = make_linear(d_model, d_model, low_rank=low_rank, rank_ratio=rank_ratio)
        self.v_proj = make_linear(d_model, d_model, low_rank=low_rank, rank_ratio=rank_ratio)
        self.out_proj = make_linear(d_model, d_model, low_rank=low_rank, rank_ratio=rank_ratio)

    def forward(
        self,
        x: torch.Tensor,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply multi-head self-attention.

        Args:
            x: [N, L, D]
            key_valid_mask: Optional bool mask [N, L] where True = valid token, False = pad.
        """
        n, seq_len, d = x.shape
        q = self.q_proj(x).reshape(n, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(n, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(n, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if key_valid_mask is not None:
            # Broadcast [N, 1, 1, L] boolean mask (True = allowed to attend)
            attn_mask = key_valid_mask[:, None, None, :]

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(n, seq_len, d)
        return self.out_proj(out)


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network with optional low-rank linear layers."""

    def __init__(
        self,
        d_model: int,
        mlp_ratio: float = 3.0,
        dropout: float = 0.1,
        low_rank: bool = False,
        rank_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        hidden = int(round(d_model * mlp_ratio * 2 / 3))
        hidden = max(32, ((hidden + 7) // 8) * 8)
        self.w_gate = make_linear(d_model, hidden, low_rank=low_rank, rank_ratio=rank_ratio)
        self.w_val = make_linear(d_model, hidden, low_rank=low_rank, rank_ratio=rank_ratio)
        self.w_out = make_linear(hidden, d_model, low_rank=low_rank, rank_ratio=rank_ratio)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_out(F.silu(self.w_gate(x)) * self.w_val(x)))


class FactorizedSpatialMarkerBlock(nn.Module):
    """VirTues-style factorized Transformer block:
       1) Spatial Attention across S patches per marker channel
       2) Marker Attention across valid M channels per spatial patch
       3) SwiGLU MLP
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 3.0,
        dropout: float = 0.1,
        low_rank: bool = False,
        rank_ratio: float = 0.5,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        self.norm_spatial = nn.LayerNorm(d_model)
        self.spatial_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            low_rank=low_rank,
            rank_ratio=rank_ratio,
        )

        self.norm_marker = nn.LayerNorm(d_model)
        self.marker_attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            low_rank=low_rank,
            rank_ratio=rank_ratio,
        )

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(
            d_model=d_model,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            low_rank=low_rank,
            rank_ratio=rank_ratio,
        )

    def _forward_impl(self, x: torch.Tensor, marker_mask: torch.Tensor) -> torch.Tensor:
        """x: [B, M, S, D], marker_mask: [B, M] bool."""
        bsz, m, s, d = x.shape

        # 1. Spatial attention (per marker)
        h = self.norm_spatial(x).reshape(bsz * m, s, d)
        h = self.spatial_attn(h).reshape(bsz, m, s, d)
        x = x + h

        # 2. Marker attention (per spatial patch, respecting variable-panel mask)
        xm = self.norm_marker(x).permute(0, 2, 1, 3).reshape(bsz * s, m, d)
        m_mask = marker_mask.unsqueeze(1).expand(bsz, s, m).reshape(bsz * s, m)
        hm = self.marker_attn(xm, key_valid_mask=m_mask)
        hm = hm.reshape(bsz, s, m, d).permute(0, 2, 1, 3)
        x = x + hm * marker_mask[:, :, None, None].to(x.dtype)

        # 3. SwiGLU FFN
        x = x + self.ffn(self.norm_ffn(x))
        return x * marker_mask[:, :, None, None].to(x.dtype)

    def forward(self, x: torch.Tensor, marker_mask: torch.Tensor) -> torch.Tensor:
        if self.grad_checkpointing and self.training:
            return checkpoint(self._forward_impl, x, marker_mask, use_reentrant=False)
        return self._forward_impl(x, marker_mask)
