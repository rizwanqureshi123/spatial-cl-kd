"""SpatialCL-KD: Native Single-Cell Spatial Niche Transformer with Low-Rank Continual Subspace Control."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spatial_kd.models.low_rank import make_linear
from spatial_kd.models.transformer import SwiGLU


class RelativeSpatialAttention(nn.Module):
    """Multi-head attention over K cells in a local niche with 2D relative geometric bias."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        low_rank: bool = True,
        rank_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.q_proj = make_linear(d_model, d_model, low_rank=low_rank, rank_ratio=rank_ratio)
        self.k_proj = make_linear(d_model, d_model, low_rank=low_rank, rank_ratio=rank_ratio)
        self.v_proj = make_linear(d_model, d_model, low_rank=low_rank, rank_ratio=rank_ratio)
        self.out_proj = make_linear(d_model, d_model, low_rank=low_rank, rank_ratio=rank_ratio)

        # Maps pairwise (dx, dy, dist, log1p(dist)) -> per-head attention logit bias
        self.rel_bias_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.Linear(32, num_heads),
        )

    def forward(self, x: torch.Tensor, rel_pos: torch.Tensor) -> torch.Tensor:
        """x: [B, K, D], rel_pos: [B, K, 2]."""
        bsz, k_len, d = x.shape
        q = self.q_proj(x).reshape(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(bsz, k_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Pairwise geometric features [B, K, K, 4]
        diff = rel_pos.unsqueeze(2) - rel_pos.unsqueeze(1)  # [B, K, K, 2]
        dist = torch.sqrt((diff**2).sum(dim=-1, keepdim=True) + 1e-6)
        geom = torch.cat([diff, dist, torch.log1p(dist)], dim=-1)
        bias = self.rel_bias_mlp(geom).permute(0, 3, 1, 2)  # [B, H, K, K]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + bias
        attn = torch.softmax(scores, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, k_len, d)
        return self.out_proj(out)


class SpatialNicheBlock(nn.Module):
    """Pre-LN Spatial Niche Transformer block with 2D geometric bias and low-rank SwiGLU."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 3.0,
        dropout: float = 0.1,
        low_rank: bool = True,
        rank_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RelativeSpatialAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            low_rank=low_rank,
            rank_ratio=rank_ratio,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(
            d_model=d_model,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            low_rank=low_rank,
            rank_ratio=rank_ratio,
        )

    def forward(self, x: torch.Tensor, rel_pos: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rel_pos)
        x = x + self.ffn(self.norm2(x))
        return x


class PanelRoutedAdapterBank(nn.Module):
    """Task-ID-free ESM-2 panel-routed lightweight low-rank adapters (SPEC-CL Novelty 3).

    Each continual stage adds one tiny rank-r residual adapter (down -> GELU -> up, zero-init up)
    keyed by that stage's mean ESM-2 panel signature. Previous adapters are frozen after their stage.
    At inference on an unseen cohort, adapters are blended automatically via ESM-2 panel cosine similarity.
    """

    def __init__(self, d_model: int, plm_dim: int = 640, adapter_rank: int = 12, temp: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.plm_dim = plm_dim
        self.adapter_rank = adapter_rank
        self.temp = temp
        self.adapters = nn.ModuleList()
        self.panel_keys: list[torch.Tensor] = []  # unit-norm [plm_dim] per stage

    def add_stage_adapter(self, panel_signature: torch.Tensor, device: torch.device) -> int:
        """Freeze prior adapters and append a fresh zero-initialized low-rank adapter for a new stage."""
        for adp in self.adapters:
            for p in adp.parameters():
                p.requires_grad_(False)

        down = nn.Linear(self.d_model, self.adapter_rank, bias=False)
        up = nn.Linear(self.adapter_rank, self.d_model, bias=False)
        nn.init.kaiming_uniform_(down.weight, a=math.sqrt(5))
        nn.init.zeros_(up.weight)  # starts as exact identity -> zero shock on stage switch!
        block = nn.Sequential(nn.LayerNorm(self.d_model), down, nn.GELU(), up).to(device)
        self.adapters.append(block)
        key = F.normalize(panel_signature.detach().float().reshape(-1), dim=0).to(device)
        self.panel_keys.append(key)
        return len(self.adapters) - 1

    def forward(
        self,
        x: torch.Tensor,
        marker_plm: torch.Tensor,
        marker_mask: torch.Tensor,
        active_stage_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """x: [B, K, D]. Returns (adapted_x, routing_weights [B, T] or None)."""
        if len(self.adapters) == 0:
            return x, None

        # During training of stage s, route cleanly through stage s's adapter (+ frozen prior residual)
        if active_stage_idx is not None and 0 <= active_stage_idx < len(self.adapters):
            delta = self.adapters[active_stage_idx](x)
            return x + delta, None

        # Task-ID-free inference: blend adapters via ESM-2 panel cosine similarity!
        valid_f = marker_mask.unsqueeze(-1).to(marker_plm.dtype)
        panel_sig = (marker_plm * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        panel_sig = F.normalize(panel_sig.float(), dim=-1)  # [B, plm_dim]

        keys = torch.stack([k.to(x.device) for k in self.panel_keys], dim=0)  # [T, plm_dim]
        sims = (panel_sig @ keys.T) / self.temp  # [B, T]
        weights = torch.softmax(sims, dim=-1).to(x.dtype)  # [B, T]

        delta = torch.zeros_like(x)
        for s_idx, adp in enumerate(self.adapters):
            delta = delta + weights[:, s_idx].view(-1, 1, 1) * adp(x)
        return x + delta, weights.detach().float()


class SpatialCLKDModel(nn.Module):
    """Panel-agnostic Single-Cell Spatial Proteomics Continual Foundation Model.

    Key differentiators vs. static KRONOS & VirTues:
      1. Native single-cell (X, Y) k-NN niche modeling directly on .h5ad (no rasterization loss).
      2. ESM-2 protein-semantic marker encoder + ESM-2 query-based whole-channel imputation decoder.
      3. Low-rank factorized spatial blocks + continual historical subspace orthogonalization.
    """

    def __init__(
        self,
        plm_dim: int = 640,
        d_model: int = 192,
        depth: int = 4,
        num_heads: int = 6,
        mlp_ratio: float = 3.0,
        dropout: float = 0.1,
        low_rank: bool = True,
        rank_ratio: float = 0.5,
        num_prototypes: int = 128,
        student_t_head: bool = False,
        abundance_residual: bool = False,
        learned_marker_vocab_size: int | None = None,
    ) -> None:
        super().__init__()
        self.plm_dim = plm_dim
        self.d_model = d_model
        self.student_t_head = student_t_head
        self.abundance_residual = abundance_residual
        self.learned_marker_emb: nn.Embedding | None = (
            nn.Embedding(learned_marker_vocab_size, plm_dim)
            if learned_marker_vocab_size is not None
            else None
        )
        if self.learned_marker_emb is not None:
            nn.init.normal_(self.learned_marker_emb.weight, std=1.0 / math.sqrt(plm_dim))

        # 1. ESM-2 marker semantic projector
        self.plm_proj = nn.Sequential(
            nn.LayerNorm(plm_dim),
            nn.Linear(plm_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 2. Panel-agnostic expression value encoder (handles arbitrary marker count M)
        self.val_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.mask_marker_embed = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        nn.init.normal_(self.mask_marker_embed, std=0.02)

        # Gated attention pooler across variable M markers per cell
        self.marker_gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.cell_in_norm = nn.LayerNorm(d_model)

        # Absolute relative-pos embedding added to niche cells
        self.pos_embed = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 3. Spatial Niche Transformer (K neighboring cells)
        self.blocks = nn.ModuleList(
            [
                SpatialNicheBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    low_rank=low_rank,
                    rank_ratio=rank_ratio,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.adapter_bank = PanelRoutedAdapterBank(d_model=d_model, plm_dim=plm_dim, adapter_rank=12)

        # Niche-level attention pooler over K cells
        self.niche_pool = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

        # 4. ESM-2 Query-Based Whole-Marker Imputation Decoder:
        # Outputs scalar mu (or Student-t params: mu, sigma, df when student_t_head=True)
        out_ch = 3 if student_t_head else 1
        self.imputation_decoder = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, out_ch),
        )

        # 5. Cross-modal ESM-2 relational alignment head (marker tokens -> PLM space)
        self.marker_to_plm = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, plm_dim),
        )

        # 6. Self-distillation heads (DINO prototype + masked-cell JEPA predictor)
        self.dino_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_prototypes, bias=False),
        )
        self.jepa_predictor = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.mask_cell_embed = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_cell_embed, std=0.02)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _parse_decoder_out(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if not self.student_t_head:
            return raw.squeeze(-1), None, None
        mu = raw[..., 0]
        sigma = F.softplus(raw[..., 1]) + 0.05
        df = F.softplus(raw[..., 2]) + 2.5
        return mu, sigma, df

    def decode_query_markers(
        self,
        center_embed: torch.Tensor,
        niche_embed: torch.Tensor,
        query_marker_plm: torch.Tensor,
        query_marker_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict expression (and Student-t sigma, df if enabled) for arbitrary ESM-2 marker queries."""
        bsz = center_embed.shape[0]
        if self.learned_marker_emb is not None and query_marker_ids is not None:
            q_ids = query_marker_ids
            if q_ids.ndim == 1:
                q_ids = q_ids.unsqueeze(0).expand(bsz, -1)
            q_plm = F.normalize(self.learned_marker_emb(q_ids), dim=-1)
        elif query_marker_plm.ndim == 2:
            q_plm = query_marker_plm.unsqueeze(0).expand(bsz, -1, -1)
        else:
            q_plm = query_marker_plm
        q_len = q_plm.shape[1]
        m_sem = self.plm_proj(q_plm)  # [B, Q, D]
        c_exp = center_embed.unsqueeze(1).expand(bsz, q_len, self.d_model)
        n_exp = niche_embed.unsqueeze(1).expand(bsz, q_len, self.d_model)
        imp_in = torch.cat([c_exp, n_exp, m_sem], dim=-1)
        mu, sigma, df = self._parse_decoder_out(self.imputation_decoder(imp_in))
        if self.student_t_head:
            return mu, sigma, df
        return mu

    def forward(
        self,
        expr: torch.Tensor,
        rel_pos: torch.Tensor,
        marker_plm: torch.Tensor,
        marker_mask: torch.Tensor,
        channel_mask: torch.Tensor | None = None,
        cell_mask: torch.Tensor | None = None,
        active_stage_idx: int | None = None,
        marker_ids: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Forward pass over a batch of single-cell spatial niches.

        Args:
            expr: [B, K, M] single-cell protein expression (k=0 is center cell).
            rel_pos: [B, K, 2] normalized relative spatial coordinates.
            marker_plm: [B, M, plm_dim] ESM-2 protein embeddings.
            marker_mask: [B, M] bool validity mask for heterogeneous panels.
            channel_mask: Optional [B, M] bool mask where True = entire channel dropped (masked!).
            cell_mask: Optional [B, K] bool mask where True = cell masked for JEPA context prediction.
            marker_ids: Optional [B, M] integer canonical marker IDs (used when learned_marker_emb is active).
        """
        bsz, k_len, m_len = expr.shape

        if self.learned_marker_emb is not None and marker_ids is not None:
            marker_plm = F.normalize(self.learned_marker_emb(marker_ids), dim=-1)

        # Project marker semantic tokens [B, M, D]
        m_sem = self.plm_proj(marker_plm)

        # Encode expression values per (cell, marker) -> [B, K, M, D]
        val_tok = self.val_proj(expr.unsqueeze(-1))
        if channel_mask is not None:
            cm = channel_mask.unsqueeze(1).unsqueeze(-1)  # [B, 1, M, 1]
            val_tok = torch.where(cm, self.mask_marker_embed.expand_as(val_tok), val_tok)

        cm_tok = val_tok + m_sem.unsqueeze(1)  # [B, K, M, D]

        # Attention-pool across ONLY unmasked valid markers to form cell embeddings [B, K, D]
        valid_for_pool = marker_mask.clone()
        if channel_mask is not None:
            unmasked_valid = valid_for_pool & (~channel_mask)
            # Fallback if all markers masked for a sample
            has_any = unmasked_valid.any(dim=-1, keepdim=True)
            valid_for_pool = torch.where(has_any, unmasked_valid, valid_for_pool)

        gate_logits = self.marker_gate(cm_tok).squeeze(-1)  # [B, K, M]
        gate_logits = gate_logits.masked_fill(~valid_for_pool.unsqueeze(1), -1e4)
        gate_w = torch.softmax(gate_logits, dim=-1)
        pooled_h = torch.sum(cm_tok * gate_w.unsqueeze(-1), dim=2)  # [B, K, D]
        if self.abundance_residual:
            # Panel-size-normalized linear abundance-weighted ESM-2 sum (0 extra params!)
            expr_vis = expr * valid_for_pool.unsqueeze(1).to(expr.dtype)
            m_norm = valid_for_pool.sum(dim=-1, keepdim=True).clamp_min(1).to(expr.dtype).sqrt().unsqueeze(-1)
            abund_h = torch.einsum("bkm,bmd->bkd", expr_vis, m_sem) / m_norm
            pooled_h = pooled_h + abund_h
        cell_h = self.cell_in_norm(pooled_h)  # [B, K, D]

        if cell_mask is not None:
            cell_h = torch.where(
                cell_mask.unsqueeze(-1),
                self.mask_cell_embed.expand_as(cell_h),
                cell_h,
            )

        # Add 2D relative position encoding (dx, dy, dist)
        dist = torch.sqrt((rel_pos**2).sum(dim=-1, keepdim=True) + 1e-6)
        cell_h = cell_h + self.pos_embed(torch.cat([rel_pos, dist], dim=-1))

        # Spatial Niche Transformer over K cells
        for blk in self.blocks:
            cell_h = blk(cell_h, rel_pos)
        cell_h = self.final_norm(cell_h)  # [B, K, D]
        cell_h, route_w = self.adapter_bank(
            cell_h,
            marker_plm=marker_plm,
            marker_mask=marker_mask,
            active_stage_idx=active_stage_idx,
        )

        center_embed = cell_h[:, 0, :]  # [B, D] contextualized center cell
        niche_w = torch.softmax(self.niche_pool(cell_h).squeeze(-1), dim=-1)
        niche_embed = torch.sum(cell_h * niche_w.unsqueeze(-1), dim=1)  # [B, D]

        # Whole-channel imputation for center cell given any marker's ESM-2 embedding [B, M]
        c_exp = center_embed.unsqueeze(1).expand(bsz, m_len, self.d_model)
        n_exp = niche_embed.unsqueeze(1).expand(bsz, m_len, self.d_model)
        imp_in = torch.cat([c_exp, n_exp, m_sem], dim=-1)
        recon_center, recon_sigma, recon_df = self._parse_decoder_out(self.imputation_decoder(imp_in))

        # Contextualized marker representations (aggregated across niche cells) for ESM-2 alignment
        marker_ctx = cm_tok.mean(dim=1)  # [B, M, D]
        plm_pred = self.marker_to_plm(marker_ctx)  # [B, M, plm_dim]

        dino_logits = self.dino_head(center_embed)
        jepa_pred = self.jepa_predictor(cell_h)

        return {
            "cell_tokens": cell_h,
            "center_embed": center_embed,
            "niche_embed": niche_embed,
            "recon_center": recon_center,
            "recon_sigma": recon_sigma,
            "recon_df": recon_df,
            "plm_pred": plm_pred,
            "dino_logits": dino_logits,
            "jepa_pred": jepa_pred,
            "route_weights": route_w,
        }
