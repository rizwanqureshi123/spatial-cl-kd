"""4-Stage Continual Low-Rank Knowledge Distillation Engine & 6-Task Evaluator (SpatialCL-KD).

Supports:
  - naive_ft          : Sequential fine-tuning (forgetting lower bound)
  - ewc               : Elastic Weight Consolidation (diagonal Fisher regularizer)
  - full_rank_kd      : Learning-without-Forgetting full-rank feature KD (M_{t-1} -> M_t)
  - cross_modal_esm2  : Cross-modal ESM-2 relational + InfoNCE alignment
  - low_rank_kd       : Truncated-SVD top-r principal subspace + low-rank Gram KD (supports :r16/:r32/:r64)
  - spatial_cl_kd     : Full SpatialCL-KD = Low-Rank SVD Subspace KD + Orthogonal Historical Subspace
                        Preservation + Zero-Replay Cross-Panel Virtual Marker Distillation + ESM-2 + JEPA
  - joint_oracle      : Offline upper-bound oracle pooling all 6 training cohorts jointly
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from spatial_kd.data.marker_vocab import MarkerVocabulary
from spatial_kd.distillation.losses import (
    CompressionKDLoss,
    CrossModalTransferLoss,
    LowRankSubspaceKDLoss,
    effective_rank,
)
from spatial_kd.distillation.teacher_cache import EMATeacher
from spatial_kd.engine.trainer import resolve_device, set_seed
from spatial_kd.single_cell.data import (
    CONTINUAL_STAGES,
    ZERO_SHOT_COHORT,
    SingleCellNicheDataset,
    collate_niche_batch,
)
from spatial_kd.single_cell.model import SpatialCLKDModel


class HistoricalSubspaceBank:
    """Maintains an orthonormal top-r historical feature subspace across continual stages."""

    def __init__(self, max_rank: int = 64) -> None:
        self.max_rank = max_rank
        self.basis: torch.Tensor | None = None  # [D, r_hist]

    @torch.no_grad()
    def update(self, embeddings: torch.Tensor) -> int:
        x = embeddings.detach().float()
        x = x - x.mean(dim=0, keepdim=True)
        if x.shape[0] < 2:
            return 0
        _, s, vh = torch.linalg.svd(x, full_matrices=False)
        k = min(max(8, self.max_rank // 2), s.shape[0])
        new_dirs = vh[:k, :].T
        if self.basis is None:
            self.basis = new_dirs
        else:
            combined = torch.cat([self.basis.to(new_dirs.device), new_dirs], dim=1)
            q, _ = torch.linalg.qr(combined, mode="reduced")
            self.basis = q[:, : min(self.max_rank, q.shape[1])]
        return int(self.basis.shape[1])

    def orthogonal_preservation_loss(
        self,
        student_embed: torch.Tensor,
        prev_teacher_embed: torch.Tensor,
    ) -> torch.Tensor:
        if self.basis is None:
            return student_embed.sum() * 0.0
        u = self.basis.to(student_embed.device)
        s = F.layer_norm(student_embed.float(), (student_embed.shape[-1],))
        t = F.layer_norm(prev_teacher_embed.detach().float(), (prev_teacher_embed.shape[-1],))
        return F.mse_loss(s @ u, t @ u)


class EWCRegularizer:
    """Diagonal Fisher Information regularizer (Elastic Weight Consolidation)."""

    def __init__(self) -> None:
        self.fisher: dict[str, torch.Tensor] = {}
        self.prev_params: dict[str, torch.Tensor] = {}

    def consolidate(
        self,
        model: SpatialCLKDModel,
        loader: DataLoader,
        device: torch.device,
        max_batches: int = 16,
    ) -> None:
        model.eval()
        accum = {n: torch.zeros_like(p, device=device) for n, p in model.named_parameters() if p.requires_grad}
        count = 0
        for b_idx, batch in enumerate(loader):
            if b_idx >= max_batches:
                break
            model.zero_grad(set_to_none=True)
            expr = batch["expr"].to(device)
            rel_pos = batch["rel_pos"].to(device)
            marker_plm = batch["marker_plm"].to(device)
            marker_mask = batch["marker_mask"].to(device)
            cmask = sample_whole_channel_mask(marker_mask, mask_ratio=0.25)
            out = model(expr, rel_pos, marker_plm, marker_mask, channel_mask=cmask)
            active = cmask & marker_mask
            if active.sum() == 0:
                continue
            loss = F.mse_loss(out["recon_center"][active], expr[:, 0, :][active])
            loss.backward()
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    accum[n] += p.grad.detach() ** 2
            count += 1

        if count > 0:
            for n, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                f_new = accum[n] / float(count)
                if n in self.fisher:
                    self.fisher[n] = 0.5 * self.fisher[n] + 0.5 * f_new
                else:
                    self.fisher[n] = f_new
                self.prev_params[n] = p.detach().clone()

    def penalty(self, model: SpatialCLKDModel) -> torch.Tensor:
        if not self.fisher:
            return next(model.parameters()).sum() * 0.0
        total = None
        for n, p in model.named_parameters():
            if n in self.fisher:
                term = (self.fisher[n] * (p - self.prev_params[n]) ** 2).sum()
                total = term if total is None else total + term
        return total if total is not None else next(model.parameters()).sum() * 0.0


def student_t_nll(
    y: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    df: torch.Tensor,
) -> torch.Tensor:
    """Heavy-tailed Student-t negative log-likelihood for asinh-normalized spatial proteomics."""
    y_f, mu_f = y.float(), mu.float()
    sig_f = sigma.float().clamp_min(1e-3)
    df_f = df.float().clamp_min(2.05)
    z2 = ((y_f - mu_f) / sig_f) ** 2
    nll = (
        -torch.lgamma(0.5 * (df_f + 1.0))
        + torch.lgamma(0.5 * df_f)
        + 0.5 * torch.log(df_f * math.pi)
        + torch.log(sig_f)
        + 0.5 * (df_f + 1.0) * torch.log1p(z2 / df_f)
    )
    return nll.mean()


def sample_whole_channel_mask(
    marker_mask: torch.Tensor,
    mask_ratio: float = 0.25,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    bsz, m = marker_mask.shape
    if generator is not None:
        rand = torch.rand((bsz, m), generator=generator).to(marker_mask.device)
    else:
        rand = torch.rand((bsz, m), device=marker_mask.device)
    cmask = (rand < mask_ratio) & marker_mask
    for i in range(bsz):
        valid = torch.where(marker_mask[i])[0]
        if valid.numel() >= 3:
            if cmask[i].sum() == 0:
                cmask[i, valid[0]] = True
            if cmask[i].sum() >= valid.numel() - 1:
                cmask[i, valid[:2]] = False
    return cmask


def _pearson_r(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.float().reshape(-1)
    t = target.float().reshape(-1)
    if p.numel() < 2:
        return 0.0
    p = p - p.mean()
    t = t - t.mean()
    return float(((p * t).sum() / (p.norm() * t.norm()).clamp_min(1e-8)).item())


@torch.no_grad()
def evaluate_cohort(
    model: SpatialCLKDModel,
    shard_dir: Path,
    cohort_name: str,
    vocab: MarkerVocabulary,
    device: torch.device,
    k_neighbors: int = 24,
    max_eval_cells: int = 2000,
    batch_size: int = 128,
) -> dict[str, Any]:
    model.eval()
    results: dict[str, Any] = {"cohort": cohort_name}

    def _extract(split: str) -> dict[str, Any] | None:
        ds = SingleCellNicheDataset(
            shard_dir=shard_dir,
            cohorts=[cohort_name],
            split=split,
            vocab=vocab,
            k_neighbors=k_neighbors,
            max_cells_per_cohort=max_eval_cells,
            seed=999,
        )
        if len(ds) == 0:
            return None
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_niche_batch)
        gen = torch.Generator(device="cpu").manual_seed(777)

        c_embs, n_embs = [], []
        ct_list, sub_list, comp_list, clin_list, coh_list = [], [], [], [], []
        imp_rs, imp_mses = [], []

        for batch in loader:
            expr = batch["expr"].to(device)
            rel_pos = batch["rel_pos"].to(device)
            marker_plm = batch["marker_plm"].to(device)
            marker_mask = batch["marker_mask"].to(device)

            out = model(expr, rel_pos, marker_plm, marker_mask)
            c_embs.append(out["center_embed"].cpu().numpy())
            n_embs.append(out["niche_embed"].cpu().numpy())
            ct_list.append(batch["cell_type"].numpy())
            sub_list.append(batch["subtype"].numpy())
            comp_list.append(batch["compartment"].numpy())
            clin_list.append(batch["clinical"].numpy())
            coh_list.append(batch["cohort_id"].numpy())

            cmask = sample_whole_channel_mask(marker_mask, mask_ratio=0.25, generator=gen)
            out_m = model(expr, rel_pos, marker_plm, marker_mask, channel_mask=cmask)
            active = cmask & marker_mask
            if active.sum() > 0:
                pred = out_m["recon_center"][active]
                targ = expr[:, 0, :][active]
                imp_rs.append(_pearson_r(pred, targ))
                imp_mses.append(float(F.mse_loss(pred, targ).item()))

        return {
            "center_embed": np.concatenate(c_embs, axis=0),
            "niche_embed": np.concatenate(n_embs, axis=0),
            "cell_type": np.concatenate(ct_list, axis=0),
            "subtype": np.concatenate(sub_list, axis=0),
            "compartment": np.concatenate(comp_list, axis=0),
            "clinical": np.concatenate(clin_list, axis=0),
            "cohort_id": np.concatenate(coh_list, axis=0),
            "imputation_r": float(np.mean(imp_rs)) if imp_rs else 0.0,
            "imputation_mse": float(np.mean(imp_mses)) if imp_mses else 0.0,
        }

    tr = _extract("train")
    va = _extract("val")
    if va is None:
        return results

    results["imputation_r"] = va["imputation_r"]
    results["imputation_mse"] = va["imputation_mse"]
    results["eff_rank"] = effective_rank(torch.from_numpy(va["center_embed"]))

    def _probe(key: str, emb_key: str = "center_embed") -> tuple[float, float, float]:
        if tr is None:
            return -1.0, -1.0, -1.0
        y_tr, y_va = tr[key], va[key]
        m_tr, m_va = y_tr >= 0, y_va >= 0
        if m_tr.sum() < 20 or m_va.sum() < 10:
            return -1.0, -1.0, -1.0
        tr_classes = np.unique(y_tr[m_tr])
        va_classes = np.unique(y_va[m_va])
        shared = np.intersect1d(tr_classes, va_classes)
        if len(shared) < 2 or len(tr_classes) > 50:
            return -1.0, -1.0, -1.0

        scaler = StandardScaler()
        xtr = scaler.fit_transform(tr[emb_key][m_tr])
        xva = scaler.transform(va[emb_key][m_va])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(max_iter=1000, C=1.0)
            clf.fit(xtr, y_tr[m_tr])
            pred = clf.predict(xva)
            f1 = float(f1_score(y_va[m_va], pred, average="macro", zero_division=0))
            bacc = float(balanced_accuracy_score(y_va[m_va], pred))

            knn = KNeighborsClassifier(
                n_neighbors=min(15, max(3, int(m_tr.sum() // 20))),
                metric="cosine",
            )
            knn.fit(xtr, y_tr[m_tr])
            pred_k = knn.predict(xva)
            knn_f1 = float(f1_score(y_va[m_va], pred_k, average="macro", zero_division=0))
        return f1, bacc, knn_f1

    for label_key, emb_key in [
        ("cell_type", "center_embed"),
        ("subtype", "center_embed"),
        ("compartment", "niche_embed"),
        ("clinical", "niche_embed"),
    ]:
        f1, bacc, knn_f1 = _probe(label_key, emb_key=emb_key)
        if f1 >= 0.0:
            results[f"{label_key}_f1"] = f1
            results[f"{label_key}_bacc"] = bacc
            results[f"{label_key}_knn_f1"] = knn_f1

    results["_val_embed"] = va["center_embed"]
    results["_val_cell_type"] = va["cell_type"]
    results["_val_cohort_id"] = va["cohort_id"]
    return results


def _batch_integration_summary(evals: dict[str, dict[str, Any]]) -> dict[str, float]:
    xs, ys, cs = [], [], []
    for res in evals.values():
        if "_val_embed" in res:
            n = min(600, len(res["_val_embed"]))
            xs.append(res["_val_embed"][:n])
            ys.append(res["_val_cell_type"][:n])
            cs.append(res["_val_cohort_id"][:n])
    if len(xs) < 2:
        return {"bio_asw": 0.0, "batch_mixing": 0.0, "batch_integration": 0.0}
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    c = np.concatenate(cs, axis=0)
    bio_asw = 0.0
    valid = y >= 0
    if valid.sum() >= 30 and len(np.unique(y[valid])) >= 2:
        bio_asw = 0.5 * (float(silhouette_score(x[valid], y[valid], metric="cosine")) + 1.0)
    batch_mix = 0.0
    if len(np.unique(c)) >= 2:
        raw_b = float(silhouette_score(x, c, metric="cosine"))
        batch_mix = float(max(0.0, 1.0 - abs(raw_b)))
    return {
        "bio_asw": bio_asw,
        "batch_mixing": batch_mix,
        "batch_integration": 0.5 * (bio_asw + batch_mix),
    }


def parse_method_spec(spec: str, default_rank: int) -> tuple[str, str, int]:
    """Parse specs like `spatial_cl_kd:r64` -> (run_name, base_method, kd_rank)."""
    if ":" in spec:
        base, tag = spec.split(":", 1)
        if tag.startswith("r") and tag[1:].isdigit():
            return spec.replace(":", "_"), base, int(tag[1:])
    return spec, spec, default_rank


def run_continual_method(
    method_spec: str,
    shard_dir: str | Path,
    output_dir: str | Path,
    esm2_path: str | None = None,
    d_model: int = 256,
    depth: int = 5,
    num_heads: int = 8,
    kd_rank: int = 32,
    low_rank_backbone: bool | None = None,
    k_neighbors: int = 24,
    max_cells_per_cohort: int = 16000,
    max_eval_cells: int = 2000,
    epochs_per_stage: int = 4,
    batch_size: int = 96,
    lr: float = 4e-4,
    seed: int = 42,
    custom_stages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run 4-stage continual learning (or joint_oracle) & 6-task benchmark."""
    run_name, method, eff_rank = parse_method_spec(method_spec, kd_rank)
    if low_rank_backbone is None:
        low_rank_backbone = method in ("low_rank_kd", "spatial_cl_kd", "spatial_cl_kd_v2", "spatial_cl_kd_t", "spec_cl")

    set_seed(seed)
    device = resolve_device("auto")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    shard_dir = Path(shard_dir)
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    vocab = MarkerVocabulary(plm_dim=640)
    esm2_loaded = 0
    if esm2_path and Path(esm2_path).exists():
        esm2_loaded = vocab.load_esm2_npz(esm2_path)

    model = SpatialCLKDModel(
        plm_dim=640,
        d_model=d_model,
        depth=depth,
        num_heads=num_heads,
        low_rank=low_rank_backbone,
        rank_ratio=0.5,
        student_t_head=(method == "spatial_cl_kd_t"),
        abundance_residual=(method == "spatial_cl_kd_v2"),
    ).to(device)

    comp_kd = CompressionKDLoss(cosine_weight=1.0, smooth_l1_weight=0.5)
    lr_kd = LowRankSubspaceKDLoss(
        rank=eff_rank,
        svd_weight=1.0,
        gram_weight=0.5,
        energy_threshold=0.90 if method == "spec_cl" else None,
    )
    xmodal_kd = CrossModalTransferLoss(temperature=0.1, nce_weight=0.4, rel_weight=0.6)
    subspace_bank = HistoricalSubspaceBank(max_rank=eff_rank)
    ewc = EWCRegularizer()

    # Zero-replay marker ESM-2 bank: stores ONLY protein semantic vectors of prior stages (0 raw cells!)
    historical_marker_bank: dict[str, np.ndarray] = {}

    prev_teacher: SpatialCLKDModel | None = None
    ema_teacher: EMATeacher | None = (
        EMATeacher(model, momentum=0.994).to(device)
        if method in ("spatial_cl_kd", "spatial_cl_kd_v2", "spatial_cl_kd_t", "spec_cl")
        else None
    )

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    # Build stage schedule (joint_oracle pools all 6 training cohorts into 1 offline stage)
    stage_defs = CONTINUAL_STAGES if custom_stages is None else custom_stages
    if method == "joint_oracle":
        all_train_cohorts = [c for st in stage_defs for c in st["cohorts"]]
        schedule = [
            {
                "stage_id": 1,
                "name": "joint_all_6_cohorts",
                "cohorts": all_train_cohorts,
                "epochs": epochs_per_stage,
            }
        ]
    else:
        schedule = [{**st, "epochs": epochs_per_stage} for st in stage_defs]

    stage_records: list[dict[str, Any]] = []
    first_seen_imp: dict[str, float] = {}
    first_seen_ct: dict[str, float] = {}
    seen_cohorts: list[str] = []
    t_start = time.perf_counter()

    for stage in schedule:
        stage_cohorts = [c for c in stage["cohorts"] if (shard_dir / f"{c}_train.npz").exists()]
        if not stage_cohorts:
            continue

        ds_train = SingleCellNicheDataset(
            shard_dir=shard_dir,
            cohorts=stage_cohorts,
            split="train",
            vocab=vocab,
            k_neighbors=k_neighbors,
            max_cells_per_cohort=max_cells_per_cohort,
            seed=seed + stage["stage_id"] * 17,
        )
        train_loader = DataLoader(
            ds_train,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_niche_batch,
            drop_last=len(ds_train) >= batch_size,
        )

        # Snapshot historical marker ESM-2 matrix for zero-replay cross-panel decoder KD
        hist_plm_tensor: torch.Tensor | None = None
        if historical_marker_bank:
            arr = np.stack(list(historical_marker_bank.values()), axis=0).astype(np.float32)
            hist_plm_tensor = torch.from_numpy(arr).to(device)  # [M_hist, 640]

        # SPEC-CL Novelty 3: freeze previous stage adapters & add one lightweight ESM-2-keyed adapter
        active_stage_idx: int | None = None
        if method == "spec_cl":
            stage_plms = np.concatenate([cd["marker_plm"] for cd in ds_train.cohort_data], axis=0)
            panel_sig = torch.from_numpy(stage_plms.mean(axis=0).astype(np.float32))
            active_stage_idx = model.adapter_bank.add_stage_adapter(panel_sig, device=device)
            if ema_teacher is not None:
                ema_teacher = EMATeacher(model, momentum=0.994).to(device)

        stage_lr = lr if stage["stage_id"] == 1 else lr * 0.70
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=stage_lr, weight_decay=0.03)
        total_steps = max(1, stage["epochs"] * len(train_loader))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

        stage_losses: list[float] = []
        stage_ranks: list[float] = []
        for _ in range(stage["epochs"]):
            model.train()
            for batch in train_loader:
                expr = batch["expr"].to(device)
                rel_pos = batch["rel_pos"].to(device)
                marker_plm = batch["marker_plm"].to(device)
                marker_mask = batch["marker_mask"].to(device)

                cmask = sample_whole_channel_mask(marker_mask, mask_ratio=0.25)
                cell_mask = torch.rand(expr.shape[:2], device=device) < 0.20
                cell_mask[:, 0] = False

                prev_out = None
                if prev_teacher is not None:
                    with torch.no_grad():
                        prev_out = prev_teacher(expr, rel_pos, marker_plm, marker_mask)

                ema_out = None
                if ema_teacher is not None:
                    with torch.no_grad():
                        ema_out = ema_teacher.model(
                            expr, rel_pos, marker_plm, marker_mask, active_stage_idx=active_stage_idx
                        )

                with torch.amp.autocast(device_type=autocast_device, dtype=amp_dtype, enabled=use_amp):
                    out = model(
                        expr,
                        rel_pos,
                        marker_plm,
                        marker_mask,
                        channel_mask=cmask,
                        cell_mask=cell_mask if method in ("spatial_cl_kd", "spatial_cl_kd_v2", "spatial_cl_kd_t", "spec_cl") else None,
                        active_stage_idx=active_stage_idx,
                    )

                    # Core Task 1: Whole-channel masked protein imputation loss
                    active = cmask & marker_mask
                    if active.sum() > 0:
                        if method == "spatial_cl_kd_t":
                            # Heavy-tailed Student-t NLL + tiny MSE anchor for sharp point predictions
                            nll = student_t_nll(
                                expr[:, 0, :][active],
                                out["recon_center"][active],
                                out["recon_sigma"][active],
                                out["recon_df"][active],
                            )
                            imp_loss = 0.25 * nll + F.mse_loss(out["recon_center"][active], expr[:, 0, :][active])
                        else:
                            imp_loss = F.mse_loss(out["recon_center"][active], expr[:, 0, :][active])
                    else:
                        imp_loss = out["recon_center"].sum() * 0.0
                    loss = imp_loss

                    if method in ("cross_modal_esm2", "spatial_cl_kd", "spatial_cl_kd_v2", "spatial_cl_kd_t", "spec_cl", "joint_oracle"):
                        loss = loss + 0.30 * xmodal_kd(out["plm_pred"], marker_plm, marker_mask)

                    if method == "ewc":
                        loss = loss + 40.0 * ewc.penalty(model)

                    if prev_out is not None:
                        if method == "full_rank_kd":
                            loss = loss + 0.50 * (
                                comp_kd(out["center_embed"], prev_out["center_embed"])
                                + 0.5 * comp_kd(out["niche_embed"], prev_out["niche_embed"])
                            )
                        elif method == "low_rank_kd":
                            l_c, lr_logs = lr_kd(out["center_embed"], prev_out["center_embed"])
                            l_n, _ = lr_kd(out["niche_embed"], prev_out["niche_embed"])
                            stage_ranks.append(lr_logs.get("lr_rank", float(eff_rank)))
                            loss = loss + 0.45 * (l_c + 0.5 * l_n)
                        elif method in ("spatial_cl_kd", "spatial_cl_kd_v2", "spatial_cl_kd_t", "spec_cl"):
                            # 1. Top-r* (energy-adaptive for spec_cl) SVD principal subspace KD
                            l_c, lr_logs = lr_kd(out["center_embed"], prev_out["center_embed"])
                            l_n, _ = lr_kd(out["niche_embed"], prev_out["niche_embed"])
                            stage_ranks.append(lr_logs.get("lr_rank", float(eff_rank)))
                            # 2. Orthogonal historical subspace preservation
                            l_orth = subspace_bank.orthogonal_preservation_loss(
                                out["center_embed"], prev_out["center_embed"]
                            )
                            loss = loss + 0.45 * (l_c + 0.5 * l_n) + 0.35 * l_orth

                            # 3. Zero-Replay Cross-Panel Virtual Marker Distillation!
                            if hist_plm_tensor is not None:
                                n_q = min(24, hist_plm_tensor.shape[0])
                                q_idx = torch.randperm(hist_plm_tensor.shape[0], device=device)[:n_q]
                                q_plm = hist_plm_tensor[q_idx]
                                if method == "spatial_cl_kd_t":
                                    with torch.no_grad():
                                        t_mu, t_sig, _ = prev_teacher.decode_query_markers(
                                            prev_out["center_embed"], prev_out["niche_embed"], q_plm
                                        )
                                        # Inverse-uncertainty confidence weights (clamped for stability)
                                        inv_sig = (1.0 / t_sig.float().clamp_min(0.05)).clamp_max(20.0)
                                        conf_w = inv_sig / (inv_sig.mean() + 1e-6)
                                    s_mu, s_sig, _ = model.decode_query_markers(
                                        out["center_embed"], out["niche_embed"], q_plm
                                    )
                                    per_elem = F.smooth_l1_loss(s_mu.float(), t_mu.float(), reduction="none")
                                    sig_align = F.smooth_l1_loss(torch.log(s_sig.float()), torch.log(t_sig.float()))
                                    loss = loss + 0.50 * (conf_w * per_elem).mean() + 0.05 * sig_align
                                else:
                                    with torch.no_grad():
                                        t_vpred = prev_teacher.decode_query_markers(
                                            prev_out["center_embed"], prev_out["niche_embed"], q_plm
                                        )
                                    s_vpred = model.decode_query_markers(
                                        out["center_embed"], out["niche_embed"], q_plm
                                    )
                                    loss = loss + 0.50 * F.smooth_l1_loss(s_vpred, t_vpred)

                    if ema_out is not None and method in ("spatial_cl_kd", "spatial_cl_kd_v2", "spatial_cl_kd_t", "spec_cl"):
                        if cell_mask.sum() > 0:
                            s_j = F.normalize(out["jepa_pred"][cell_mask].float(), dim=-1)
                            t_j = F.normalize(ema_out["cell_tokens"][cell_mask].detach().float(), dim=-1)
                            loss = loss + 0.20 * (1.0 - (s_j * t_j).sum(dim=-1)).mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                if ema_teacher is not None:
                    ema_teacher.update(model)
                stage_losses.append(float(loss.detach().item()))

        # Record canonical marker ESM-2 vectors from this stage (zero raw data!)
        for cd in ds_train.cohort_data:
            for m_name, m_vec in zip(cd["markers"], cd["marker_plm"]):
                historical_marker_bank[m_name] = m_vec

        if method == "ewc":
            ewc.consolidate(model, train_loader, device)

        if method in ("spatial_cl_kd", "spatial_cl_kd_v2", "spatial_cl_kd_t", "spec_cl"):
            model.eval()
            collected = []
            with torch.no_grad():
                for b_idx, batch in enumerate(train_loader):
                    if b_idx >= 16:
                        break
                    out = model(
                        batch["expr"].to(device),
                        batch["rel_pos"].to(device),
                        batch["marker_plm"].to(device),
                        batch["marker_mask"].to(device),
                        active_stage_idx=active_stage_idx,
                    )
                    collected.append(out["center_embed"].cpu())
            if collected:
                subspace_bank.update(torch.cat(collected, dim=0))

        if method in ("full_rank_kd", "low_rank_kd", "spatial_cl_kd", "spatial_cl_kd_v2", "spatial_cl_kd_t", "spec_cl"):
            prev_teacher = copy.deepcopy(model).eval()
            for p in prev_teacher.parameters():
                p.requires_grad_(False)

        for c in stage_cohorts:
            if c not in seen_cohorts:
                seen_cohorts.append(c)

        eval_targets = list(seen_cohorts)
        if (shard_dir / f"{ZERO_SHOT_COHORT}_val.npz").exists() and ZERO_SHOT_COHORT not in eval_targets:
            eval_targets.append(ZERO_SHOT_COHORT)

        raw_evals: dict[str, dict[str, Any]] = {}
        clean_evals: dict[str, dict[str, float]] = {}
        for cname in eval_targets:
            res = evaluate_cohort(
                model=model,
                shard_dir=shard_dir,
                cohort_name=cname,
                vocab=vocab,
                device=device,
                k_neighbors=k_neighbors,
                max_eval_cells=max_eval_cells,
                batch_size=max(64, batch_size),
            )
            raw_evals[cname] = res
            clean_evals[cname] = {
                k: float(v) for k, v in res.items() if not k.startswith("_") and isinstance(v, (int, float))
            }

        for c in stage_cohorts:
            if c not in first_seen_imp and c in clean_evals:
                first_seen_imp[c] = clean_evals[c].get("imputation_r", 0.0)
            if c not in first_seen_ct and "cell_type_f1" in clean_evals.get(c, {}):
                first_seen_ct[c] = clean_evals[c]["cell_type_f1"]

        batch_int = _batch_integration_summary(raw_evals)
        stage_records.append(
            {
                "stage_id": stage["stage_id"],
                "stage_name": stage["name"],
                "mean_loss": float(np.mean(stage_losses)) if stage_losses else 0.0,
                "mean_adaptive_rank": float(np.mean(stage_ranks)) if stage_ranks else 0.0,
                "cohorts": clean_evals,
                "batch_integration": batch_int,
                "zero_shot_skin": clean_evals.get(ZERO_SHOT_COHORT, {}),
            }
        )

    final_stage = stage_records[-1]
    final_cohorts = final_stage["cohorts"]
    bwt_imp_vals = [
        final_cohorts[c]["imputation_r"] - first_seen_imp[c]
        for c in first_seen_imp
        if c in final_cohorts and c not in CONTINUAL_STAGES[-1]["cohorts"]
    ]
    bwt_ct_vals = [
        final_cohorts[c]["cell_type_f1"] - first_seen_ct[c]
        for c in first_seen_ct
        if c in final_cohorts and "cell_type_f1" in final_cohorts[c] and c not in CONTINUAL_STAGES[-1]["cohorts"]
    ]

    zs = final_stage.get("zero_shot_skin", {})
    seen_imp_mean = float(
        np.mean([final_cohorts[c]["imputation_r"] for c in seen_cohorts if c in final_cohorts])
    )
    ct_scores = [
        final_cohorts[c]["cell_type_f1"]
        for c in seen_cohorts
        if c in final_cohorts and "cell_type_f1" in final_cohorts[c]
    ]
    seen_ct_mean = float(np.mean(ct_scores)) if ct_scores else 0.0
    breast_sub = final_cohorts.get("IMC_human_Breast_breast_Cords-33", {}).get("subtype_f1", 0.0)
    brain_tx = final_cohorts.get("CODEX_human_Brain_glioma_f9hfcfyt93-1", {}).get("clinical_f1", 0.0)

    bwt_imp = float(np.mean(bwt_imp_vals)) if bwt_imp_vals else 0.0
    bwt_ct = float(np.mean(bwt_ct_vals)) if bwt_ct_vals else 0.0
    elapsed_s = float(time.perf_counter() - t_start)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else 0.0
    )

    zs_ct_f1 = float(zs.get("cell_type_f1", 0.0))
    zs_imp_r = float(zs.get("imputation_r", 0.0))
    zs_clin_f1 = float(zs.get("clinical_f1", 0.0))
    batch_int_score = float(final_stage["batch_integration"]["batch_integration"])

    anti_forget_term = max(0.0, 1.0 + 2.0 * min(0.0, bwt_imp))
    composite = (
        0.25 * zs_ct_f1
        + 0.20 * max(0.0, zs_imp_r)
        + 0.20 * seen_ct_mean
        + 0.15 * max(0.0, seen_imp_mean)
        + 0.10 * batch_int_score
        + 0.10 * anti_forget_term
    )

    summary = {
        "method": run_name,
        "base_method": method,
        "esm2_loaded": esm2_loaded,
        "params_m": float(model.parameter_count() / 1e6),
        "kd_rank": eff_rank,
        "low_rank_backbone": low_rank_backbone,
        "elapsed_sec": elapsed_s,
        "peak_vram_mb": peak_vram_mb,
        "zs_skin_ct_f1": zs_ct_f1,
        "zs_skin_imp_r": zs_imp_r,
        "zs_skin_groups_f1": zs_clin_f1,
        "seen_ct_f1_mean": seen_ct_mean,
        "seen_imp_r_mean": seen_imp_mean,
        "breast_subtype2_f1": float(breast_sub),
        "brain_treatment_f1": float(brain_tx),
        "bwt_imp_r": bwt_imp,
        "bwt_ct_f1": bwt_ct,
        "batch_integration": batch_int_score,
        "composite_score": float(composite),
    }

    torch.save({"state_dict": model.state_dict(), "summary": summary}, run_dir / "final_checkpoint.pt")
    report = {"summary": summary, "stages": stage_records}
    with (run_dir / "report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
