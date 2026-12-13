"""Compact Panel-Agnostic Low-Rank Multiplex Tissue Image Transformer (SpatialCL-KD-Img).

Designed to distill directly from pixel-level spatial proteomics foundation models
(e.g., VirTues-SP32, 42.45M params, Nature 2026) into an ~4M-parameter (~10x smaller,
>15x faster) low-rank spatial ViT that operates over arbitrary antibody panels via
frozen ESM-2 protein embeddings and supports continual zero-replay adaptation across
imaging platforms (IMC -> CycIF).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from spatial_kd.models.low_rank import LowRankLinear


def _make_linear(in_dim: int, out_dim: int, low_rank: bool, rank_ratio: float, bias: bool = True) -> nn.Module:
    if not low_rank:
        return nn.Linear(in_dim, out_dim, bias=bias)
    rank = max(16, int(min(in_dim, out_dim) * rank_ratio))
    return LowRankLinear(in_dim, out_dim, rank=rank, bias=bias)


def build_2d_sincos_pos_embed(grid_h: int, grid_w: int, dim: int, device: torch.device) -> torch.Tensor:
    """Return [grid_h * grid_w, dim] 2D sinusoidal positional embeddings."""
    half = dim // 2
    quarter = half // 2
    omega = torch.exp(torch.arange(quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, quarter)))
    ys = torch.arange(grid_h, device=device, dtype=torch.float32)
    xs = torch.arange(grid_w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = xx.reshape(-1, 1) * omega.unsqueeze(0)
    pe = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    if pe.shape[-1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[-1]))
    return pe


class LowRankSpatialViTBlock(nn.Module):
    """Pre-norm 2D spatial Transformer block with optional LowRankLinear projections."""

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        mlp_ratio: float = 3.0,
        low_rank: bool = True,
        rank_ratio: float = 0.5,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        hidden = int(d_model * mlp_ratio)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = _make_linear(d_model, d_model * 3, low_rank=low_rank, rank_ratio=rank_ratio)
        self.proj = _make_linear(d_model, d_model, low_rank=low_rank, rank_ratio=rank_ratio)

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = _make_linear(d_model, hidden, low_rank=low_rank, rank_ratio=rank_ratio)
        self.fc2 = _make_linear(hidden, d_model, low_rank=low_rank, rank_ratio=rank_ratio)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0)
        attn = attn.transpose(1, 2).reshape(B, N, D)
        x = x + self.drop(self.proj(attn))

        h2 = self.norm2(x)
        x = x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(h2)))))
        return x


class SpatialCLKDImageModel(nn.Module):
    """Panel-agnostic low-rank multiplex tissue ViT with ESM-2 marker conditioning.

    Input:
      - image: [B, C, H, W] (H=W=128, patch_size=8 -> 16x16=256 spatial tokens)
      - esm_emb: [C, 640] frozen ESM-2 protein language embeddings for the C channels
      - mask: optional [B, C, H//8, W//8] boolean mask (True = masked / hidden from encoder)
    Outputs:
      - patch_tokens: [B, H//8, W//8, d_model] compact spatial patch representations
      - teacher_proj: [B, H//8, W//8, teacher_dim] projected tokens aligned to VirTues-SP32 (512-d)
      - recon: [B, C_q, H, W] reconstructed multiplex image for arbitrary query ESM-2 markers
    """

    def __init__(
        self,
        esm_dim: int = 640,
        d_model: int = 256,
        chan_dim: int = 192,
        depth: int = 6,
        num_heads: int = 8,
        patch_size: int = 8,
        low_rank: bool = True,
        rank_ratio: float = 0.5,
        teacher_dim: int = 512,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.esm_dim = esm_dim
        self.d_model = d_model
        self.chan_dim = chan_dim
        self.patch_size = patch_size

        # Shared single-channel patch stem (captures fine local staining morphology inside each 8x8 patch)
        self.patch_stem = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, chan_dim, kernel_size=4, stride=4, padding=0),
        )
        # Marker-aware ESM-2 FiLM conditioning + multi-query channel pooling into spatial tokens
        self.esm_to_film = nn.Sequential(
            nn.Linear(esm_dim, chan_dim * 2),
            nn.GELU(),
            nn.Linear(chan_dim * 2, chan_dim * 2),
        )
        self.esm_to_model = nn.Linear(esm_dim, d_model)
        self.chan_to_model = nn.Linear(chan_dim, d_model)
        self.chan_gate = nn.Linear(chan_dim, 4)  # 4 parallel channel attention heads
        self.in_norm = nn.LayerNorm(d_model)

        # Low-rank 2D Spatial ViT encoder over the H/8 x W/8 spatial grid
        self.blocks = nn.ModuleList(
            [
                LowRankSpatialViTBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=3.0,
                    low_rank=low_rank,
                    rank_ratio=rank_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)

        # Projection head to VirTues-SP32 teacher patch_summary space (512-d)
        self.teacher_proj = nn.Sequential(
            nn.Linear(d_model, teacher_dim),
            nn.GELU(),
            nn.Linear(teacher_dim, teacher_dim),
        )

        # Query-based ESM-2 Whole-Channel Pixel Decoder (virtual staining / inpainting)
        self.query_esm_proj = nn.Sequential(
            nn.Linear(esm_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.decoder_film = nn.Linear(d_model, d_model * 2)
        self.decoder_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, patch_size * patch_size),
        )
        # Lightweight 3x3 seam-removal conv refiner over decoded 128x128 staining maps
        self.spatial_refine = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
        )

    def encode(
        self,
        image: torch.Tensor,
        esm_emb: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, C, H, W] multiplex crops into [B, Gh, Gw, d_model] spatial tokens."""
        B, C, H, W = image.shape
        Gh, Gw = H // self.patch_size, W // self.patch_size
        N = Gh * Gw

        # Zero out masked channel-patches at pixel level before conv stem
        if mask is not None:
            # mask: [B, C, Gh, Gw] True = hidden
            px_mask = mask.repeat_interleave(self.patch_size, dim=2).repeat_interleave(self.patch_size, dim=3)
            x_in = image.masked_fill(px_mask, 0.0)
            vis = (~mask).float().view(B, C, N, 1)  # [B, C, N, 1]
        else:
            x_in = image
            vis = torch.ones((B, C, N, 1), device=image.device, dtype=image.dtype)

        # Shared single-channel patch stem: [B*C, 1, H, W] -> [B, C, N, chan_dim]
        feat = self.patch_stem(x_in.reshape(B * C, 1, H, W))  # [B*C, chan_dim, Gh, Gw]
        feat = feat.flatten(2).transpose(1, 2).view(B, C, N, self.chan_dim)

        # ESM-2 FiLM modulation per marker channel
        esm_n = F.normalize(esm_emb.float(), dim=-1).to(feat.dtype)  # [C, esm_dim]
        film = self.esm_to_film(esm_n)  # [C, 2*chan_dim]
        gamma, beta = film.chunk(2, dim=-1)
        feat = feat * (1.0 + 0.25 * torch.tanh(gamma).view(1, C, 1, self.chan_dim)) + beta.view(1, C, 1, self.chan_dim)

        # Mask-aware 4-head attention + mean pooling across visible channels at every spatial patch
        logits = self.chan_gate(feat)  # [B, C, N, 4]
        logits = logits.masked_fill(vis < 0.5, -1e4)
        attn_w = torch.softmax(logits, dim=1) * vis  # [B, C, N, 4]
        attn_w = attn_w / (attn_w.sum(dim=1, keepdim=True) + 1e-6)
        # Split chan_dim into 4 chunks and attend independently per head -> preserves distinct lineage signals!
        feat_h = feat.view(B, C, N, 4, self.chan_dim // 4)
        pooled = (feat_h * attn_w.unsqueeze(-1)).sum(dim=1).reshape(B, N, self.chan_dim)

        # Abundance-weighted ESM-2 patch summary (exact patch mean intensity per visible channel)
        patch_means = F.avg_pool2d(x_in.reshape(B * C, 1, H, W), kernel_size=self.patch_size, stride=self.patch_size)
        patch_means = patch_means.view(B, C, N) * vis.squeeze(-1)  # [B, C, N]
        esm_proj = self.esm_to_model(esm_n)  # [C, d_model]
        abund_esm = torch.einsum("bcn,cd->bnd", patch_means, esm_proj) / (vis.squeeze(-1).sum(dim=1, keepdim=False).unsqueeze(-1) + 1e-6)

        mean_feat = (feat * vis).sum(dim=1) / (vis.sum(dim=1) + 1e-6)
        tokens = self.in_norm(self.chan_to_model(0.5 * (pooled + mean_feat)) + abund_esm)  # [B, N, d_model]

        # 2D sinusoidal positional embeddings
        pe = build_2d_sincos_pos_embed(Gh, Gw, self.d_model, image.device).to(tokens.dtype)
        tokens = tokens + pe.unsqueeze(0)

        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.out_norm(tokens)

        proj = self.teacher_proj(tokens)
        return tokens.view(B, Gh, Gw, self.d_model), proj.view(B, Gh, Gw, -1)

    def decode_channels(self, patch_tokens: torch.Tensor, query_esm: torch.Tensor) -> torch.Tensor:
        """Decode arbitrary query protein channels [C_q, 640] from [B, Gh, Gw, d_model] tokens -> [B, C_q, H, W]."""
        B, Gh, Gw, D = patch_tokens.shape
        N = Gh * Gw
        C_q = query_esm.shape[0]
        p = self.patch_size

        q = self.query_esm_proj(F.normalize(query_esm.float(), dim=-1).to(patch_tokens.dtype))  # [C_q, D]
        scale, shift = self.decoder_film(q).chunk(2, dim=-1)  # [C_q, D]

        # Broadcast spatial tokens [B, 1, N, D] with query protein FiLM [1, C_q, 1, D]
        tok = patch_tokens.reshape(B, 1, N, D)
        h = tok * (1.0 + scale.view(1, C_q, 1, D)) + shift.view(1, C_q, 1, D)
        patches = self.decoder_head(h)  # [B, C_q, N, p*p]
        patches = patches.view(B, C_q, Gh, Gw, p, p).permute(0, 1, 2, 4, 3, 5).contiguous()
        img = patches.view(B * C_q, 1, Gh * p, Gw * p)
        img = img + self.spatial_refine(img)
        return img.view(B, C_q, Gh * p, Gw * p)

    def forward(
        self,
        image: torch.Tensor,
        esm_emb: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        query_esm: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        patch_tokens, teacher_proj = self.encode(image, esm_emb, mask=mask)
        q_esm = esm_emb if query_esm is None else query_esm
        recon = self.decode_channels(patch_tokens, q_esm)
        return {
            "patch_tokens": patch_tokens,
            "teacher_proj": teacher_proj,
            "recon": recon,
        }
