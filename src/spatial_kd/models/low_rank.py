"""Low-rank linear factorization and truncated-SVD initialization utilities."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LowRankLinear(nn.Module):
    """Rank-r factorized linear projection: y = x @ A^T @ B^T + bias.

    Reduces parameters and compute from O(d_in * d_out) to O(r * (d_in + d_out)).
    Supports truncated-SVD initialization from a full-rank teacher weight matrix.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = max(1, min(rank, min(in_features, out_features)))

        self.down = nn.Linear(in_features, self.rank, bias=False)
        self.up = nn.Linear(self.rank, out_features, bias=bias)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.xavier_uniform_(self.up.weight, gain=1.0 / math.sqrt(2.0))
        if self.up.bias is not None:
            nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))

    @torch.no_grad()
    def init_from_full_weight(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> float:
        """Initialize (up, down) via balanced truncated SVD: W ~ (U_r S_r^{1/2})(S_r^{1/2} V_r^T).

        Returns the fraction of Frobenius energy preserved by rank r.
        """
        w = weight.detach().float()
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        r = min(self.rank, s.shape[0])
        sqrt_s = torch.sqrt(s[:r].clamp_min(1e-8))
        # up.weight: [out, r], down.weight: [r, in]
        self.up.weight.zero_()
        self.down.weight.zero_()
        self.up.weight[:, :r].copy_(u[:, :r] * sqrt_s.unsqueeze(0))
        self.down.weight[:r, :].copy_(sqrt_s.unsqueeze(1) * vh[:r, :])
        if self.up.bias is not None and bias is not None:
            self.up.bias.copy_(bias.detach())

        total_energy = float((s**2).sum().item()) + 1e-12
        kept_energy = float((s[:r] ** 2).sum().item())
        return kept_energy / total_energy


def make_linear(
    in_features: int,
    out_features: int,
    low_rank: bool = False,
    rank_ratio: float = 0.5,
    min_rank: int = 16,
    bias: bool = True,
) -> nn.Module:
    if not low_rank:
        return nn.Linear(in_features, out_features, bias=bias)
    max_r = min(in_features, out_features)
    rank = max(min(min_rank, max_r), int(round(max_r * rank_ratio)))
    # Only factorize when it actually saves parameters
    if rank * (in_features + out_features) >= in_features * out_features:
        return nn.Linear(in_features, out_features, bias=bias)
    return LowRankLinear(in_features, out_features, rank=rank, bias=bias)


@torch.no_grad()
def svd_init_low_rank_from_linear(
    student_layer: LowRankLinear,
    teacher_layer: nn.Linear,
) -> float:
    """Initialize a LowRankLinear student layer from a matching-shape teacher nn.Linear."""
    if (
        student_layer.in_features != teacher_layer.in_features
        or student_layer.out_features != teacher_layer.out_features
    ):
        raise ValueError(
            f"Shape mismatch: student ({student_layer.in_features}->{student_layer.out_features}) "
            f"vs teacher ({teacher_layer.in_features}->{teacher_layer.out_features})"
        )
    return student_layer.init_from_full_weight(teacher_layer.weight, teacher_layer.bias)
