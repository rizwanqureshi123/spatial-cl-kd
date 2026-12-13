"""Single-GPU offline teacher embedding cache & EMA self-distillation teacher."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class EMATeacher:
    """Exponential Moving Average (EMA) copy of the student backbone for DINOv2/I-JEPA KD."""

    def __init__(self, student: nn.Module, momentum: float = 0.996) -> None:
        self.momentum = momentum
        self.model = copy.deepcopy(student)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, student: nn.Module, momentum: float | None = None) -> None:
        m = self.momentum if momentum is None else momentum
        for p_t, p_s in zip(self.model.parameters(), student.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)

    def to(self, device: torch.device | str) -> "EMATeacher":
        self.model.to(device)
        return self


class OfflineTeacherCache:
    """Disk-backed FP16 cache of frozen teacher embeddings for zero-VRAM-overhead KD.

    Pre-extract embeddings from large teachers (e.g., VirTues, UNI/Virchow H&E pathology FM,
    or cohort-specific specialists) once in FP16 to disk, then stream them during student training.
    """

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_index: dict[str, dict[str, np.ndarray]] = {}

    def _safe_filename(self, sample_id: str) -> Path:
        safe = sample_id.replace("/", "__").replace("::", "__")
        return self.cache_dir / f"{safe}.npz"

    def put(self, sample_id: str, embeddings: dict[str, torch.Tensor | np.ndarray]) -> None:
        payload: dict[str, np.ndarray] = {}
        for k, v in embeddings.items():
            arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
            payload[k] = arr.astype(np.float16)
        np.savez_compressed(self._safe_filename(sample_id), **payload)

    def get(self, sample_id: str) -> dict[str, torch.Tensor] | None:
        if sample_id in self._mem_index:
            return {k: torch.from_numpy(v.astype(np.float32)) for k, v in self._mem_index[sample_id].items()}
        fp = self._safe_filename(sample_id)
        if not fp.exists():
            return None
        with np.load(fp, allow_pickle=False) as z:
            loaded = {k: z[k] for k in z.files}
        self._mem_index[sample_id] = loaded
        return {k: torch.from_numpy(v.astype(np.float32)) for k, v in loaded.items()}


class OnlineReferenceTeacherEnsemble(nn.Module):
    """Lightweight multi-teacher reference harness used when offline cache is not precomputed.

    Produces structured teacher targets for:
      - `virtues`: larger SpatialKDBackbone teacher
      - `pathology`: spatial-morphology teacher projection
      - `cohort_specialist`: marker-coexpression specialist projection
    """

    def __init__(
        self,
        virtues_teacher: nn.Module,
        teacher_dims: dict[str, int],
    ) -> None:
        super().__init__()
        self.virtues_teacher = virtues_teacher
        self.virtues_teacher.eval()
        for p in self.virtues_teacher.parameters():
            p.requires_grad_(False)

        t_dim = virtues_teacher.cfg.d_model
        self.aux_heads = nn.ModuleDict()
        for name, out_dim in teacher_dims.items():
            if name == "virtues":
                continue
            proj = nn.Linear(t_dim, out_dim, bias=False)
            nn.init.orthogonal_(proj.weight)
            for p in proj.parameters():
                p.requires_grad_(False)
            self.aux_heads[name] = proj

    @torch.no_grad()
    def forward(
        self,
        images: torch.Tensor,
        marker_plm: torch.Tensor,
        marker_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        out = self.virtues_teacher(images, marker_plm, marker_mask, token_mask=None)
        tissue = out["tissue_embed"]
        spatial_mean = out["spatial_tokens"].mean(dim=1)
        marker_mean = (out["marker_tokens"] * marker_mask.unsqueeze(-1)).sum(dim=1) / (
            marker_mask.sum(dim=1, keepdim=True).clamp_min(1)
        )

        targets: dict[str, torch.Tensor] = {"virtues": tissue}
        present: dict[str, torch.Tensor] = {
            "virtues": torch.ones(tissue.shape[0], dtype=torch.bool, device=tissue.device)
        }
        for name, head in self.aux_heads.items():
            src = spatial_mean if "path" in name else marker_mean
            targets[name] = head(src)
            present[name] = torch.ones(tissue.shape[0], dtype=torch.bool, device=tissue.device)
        return targets, present
