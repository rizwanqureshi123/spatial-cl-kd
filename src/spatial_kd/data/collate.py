"""Dynamic multi-cohort collation with variable marker-panel padding & subsampling."""

from __future__ import annotations

from typing import Any

import torch


def collate_spatial_batch(
    batch: list[dict[str, Any]],
    max_markers: int | None = None,
) -> dict[str, Any]:
    """Pad heterogeneous marker panels to the batch max (capped by max_markers).

    Each input sample contains:
      - image: FloatTensor [M_i, H, W]
      - marker_ids: LongTensor [M_i]
      - marker_plm: FloatTensor [M_i, plm_dim]
      - niche_label: int (tissue/niche class for evaluation)
      - cohort_id: int
      - sample_id: str
      - optional teacher_targets: dict[str, FloatTensor]
    """
    bsz = len(batch)
    h, w = batch[0]["image"].shape[-2:]
    plm_dim = batch[0]["marker_plm"].shape[-1]

    # Optional random marker subsampling to bound single-GPU VRAM and regularize panels
    processed: list[dict[str, Any]] = []
    for item in batch:
        m = item["image"].shape[0]
        if max_markers is not None and m > max_markers:
            perm = torch.randperm(m)[:max_markers]
            perm, _ = torch.sort(perm)
            item = {
                **item,
                "image": item["image"][perm],
                "marker_ids": item["marker_ids"][perm],
                "marker_plm": item["marker_plm"][perm],
            }
        processed.append(item)

    m_max = max(item["image"].shape[0] for item in processed)

    images = torch.zeros((bsz, m_max, h, w), dtype=torch.float32)
    marker_ids = torch.zeros((bsz, m_max), dtype=torch.long)
    marker_plm = torch.zeros((bsz, m_max, plm_dim), dtype=torch.float32)
    marker_mask = torch.zeros((bsz, m_max), dtype=torch.bool)
    niche_labels = torch.zeros((bsz,), dtype=torch.long)
    cohort_ids = torch.zeros((bsz,), dtype=torch.long)
    sample_ids: list[str] = []

    for i, item in enumerate(processed):
        m = item["image"].shape[0]
        images[i, :m] = item["image"]
        marker_ids[i, :m] = item["marker_ids"]
        marker_plm[i, :m] = item["marker_plm"]
        marker_mask[i, :m] = True
        niche_labels[i] = int(item.get("niche_label", -1))
        cohort_ids[i] = int(item.get("cohort_id", 0))
        sample_ids.append(str(item.get("sample_id", f"sample_{i}")))

    out: dict[str, Any] = {
        "images": images,
        "marker_ids": marker_ids,
        "marker_plm": marker_plm,
        "marker_mask": marker_mask,
        "niche_labels": niche_labels,
        "cohort_ids": cohort_ids,
        "sample_ids": sample_ids,
    }

    # Collate optional pre-cached teacher embeddings (offline FP16 cache)
    all_teacher_keys: set[str] = set()
    for item in processed:
        if "teacher_targets" in item and item["teacher_targets"]:
            all_teacher_keys.update(item["teacher_targets"].keys())

    if all_teacher_keys:
        teacher_targets: dict[str, torch.Tensor] = {}
        teacher_present: dict[str, torch.Tensor] = {}
        for tkey in sorted(all_teacher_keys):
            sample_tensor = next(
                item["teacher_targets"][tkey]
                for item in processed
                if tkey in item.get("teacher_targets", {})
            )
            stacked = torch.zeros((bsz, *sample_tensor.shape), dtype=torch.float32)
            present = torch.zeros((bsz,), dtype=torch.bool)
            for i, item in enumerate(processed):
                tt = item.get("teacher_targets", {})
                if tkey in tt:
                    stacked[i] = tt[tkey].float()
                    present[i] = True
            teacher_targets[tkey] = stacked
            teacher_present[tkey] = present
        out["teacher_targets"] = teacher_targets
        out["teacher_present"] = teacher_present

    return out
