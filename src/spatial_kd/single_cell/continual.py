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
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

from spatial_kd.data.marker_vocab import MarkerVocabulary, canonicalize_marker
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


class GradientProjectionMemory:
    """Gradient Projection Memory (Saha et al., ICLR 2021) for continual Transformer layers.

    After each stage, collects activations entering each Linear layer inside `model.blocks`,
    extracts the top-energy orthonormal basis U via SVD (energy threshold `threshold`), and
    merges orthogonal new directions into the per-layer memory bank. During subsequent stages,
    projects weight gradients G <- G - (G @ U) @ U^T before optimizer.step().
    """

    def __init__(self, threshold: float = 0.92, max_rank: int = 64) -> None:
        self.threshold = threshold
        self.max_rank = max_rank
        self.bases: dict[str, torch.Tensor] = {}  # layer_name -> [in_dim, r]

    @staticmethod
    def _target_linears(model: SpatialCLKDModel) -> list[tuple[str, nn.Linear]]:
        targets: list[tuple[str, nn.Linear]] = []
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and (name.startswith("blocks.") or name.startswith("plm_proj.") or name.startswith("imputation_decoder.")):
                if mod.in_features >= 16:
                    targets.append((name, mod))
        return targets

    @torch.no_grad()
    def update(
        self,
        model: SpatialCLKDModel,
        loader: DataLoader,
        device: torch.device,
        max_batches: int = 12,
        max_samples_per_layer: int = 2048,
    ) -> int:
        model.eval()
        captured: dict[str, list[torch.Tensor]] = {}
        hooks = []

        def _make_hook(lname: str):
            def _hook(_mod, inp, _out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                if x.shape[0] > 256:
                    idx = torch.randperm(x.shape[0], device=x.device)[:256]
                    x = x[idx]
                captured.setdefault(lname, []).append(x.cpu())
            return _hook

        for lname, mod in self._target_linears(model):
            hooks.append(mod.register_forward_hook(_make_hook(lname)))

        try:
            for b_idx, batch in enumerate(loader):
                if b_idx >= max_batches:
                    break
                model(
                    batch["expr"].to(device),
                    batch["rel_pos"].to(device),
                    batch["marker_plm"].to(device),
                    batch["marker_mask"].to(device),
                    marker_ids=batch["marker_ids"].to(device),
                )
        finally:
            for h in hooks:
                h.remove()

        total_rank = 0
        for lname, chunks in captured.items():
            mat = torch.cat(chunks, dim=0)
            if mat.shape[0] > max_samples_per_layer:
                mat = mat[:max_samples_per_layer]
            # mat: [N, D_in]; represent as [D_in, N]
            r_mat = mat.T.float()
            if lname in self.bases:
                u_old = self.bases[lname].cpu()
                # Residual component orthogonal to existing memory basis
                proj = u_old @ (u_old.T @ r_mat)
                r_hat = r_mat - proj
                total_e = float((r_mat ** 2).sum().item()) + 1e-8
                old_e = float((proj ** 2).sum().item())
                u_new, s_new, _ = torch.linalg.svd(r_hat, full_matrices=False)
                s2 = (s_new ** 2).numpy()
                cum = old_e + np.cumsum(s2)
                need = int(np.searchsorted(cum / total_e, self.threshold) + 1)
                need = max(1, min(need, u_new.shape[1], max(1, self.max_rank - u_old.shape[1])))
                merged = torch.cat([u_old, u_new[:, :need]], dim=1)
                q, _ = torch.linalg.qr(merged, mode="reduced")
                self.bases[lname] = q[:, : min(self.max_rank, q.shape[1])].to(device)
            else:
                u, s, _ = torch.linalg.svd(r_mat, full_matrices=False)
                s2 = (s ** 2).numpy()
                cum = np.cumsum(s2) / (float(s2.sum()) + 1e-8)
                k = int(np.searchsorted(cum, self.threshold) + 1)
                k = max(1, min(k, u.shape[1], self.max_rank))
                self.bases[lname] = u[:, :k].to(device)
            total_rank += int(self.bases[lname].shape[1])
        return total_rank

    @torch.no_grad()
    def project_gradients(self, model: SpatialCLKDModel) -> None:
        if not self.bases:
            return
        for lname, mod in self._target_linears(model):
            if lname in self.bases and mod.weight.grad is not None:
                u = self.bases[lname].to(mod.weight.grad.device, dtype=mod.weight.grad.dtype)
                g = mod.weight.grad
                # g: [out_dim, in_dim], u: [in_dim, r]
                mod.weight.grad = g - (g @ u) @ u.T


def randomize_vocab_embeddings(vocab: MarkerVocabulary, seed: int = 12345) -> None:
    """Replace all marker embeddings in vocab with pure random unit-norm Gaussian vectors (no bio structure)."""
    for m_name in list(vocab._embeddings.keys()):
        if m_name == "<PAD>":
            continue
        h = int(hashlib.sha256(f"pure_random::{seed}::{m_name}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        vec = rng.standard_normal(vocab.plm_dim).astype(np.float32)
        vec /= np.linalg.norm(vec) + 1e-8
        vocab._embeddings[m_name] = vec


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
        ct_list, sub_list, comp_list, clin_list, coh_list, fov_list = [], [], [], [], [], []
        imp_rs, imp_mses = [], []
        fov_preds: dict[int, list[np.ndarray]] = {}
        fov_targs: dict[int, list[np.ndarray]] = {}

        for batch in loader:
            expr = batch["expr"].to(device)
            rel_pos = batch["rel_pos"].to(device)
            marker_plm = batch["marker_plm"].to(device)
            marker_mask = batch["marker_mask"].to(device)
            marker_ids = batch["marker_ids"].to(device)

            out = model(expr, rel_pos, marker_plm, marker_mask, marker_ids=marker_ids)
            c_embs.append(out["center_embed"].cpu().numpy())
            n_embs.append(out["niche_embed"].cpu().numpy())
            ct_list.append(batch["cell_type"].numpy())
            sub_list.append(batch["subtype"].numpy())
            comp_list.append(batch["compartment"].numpy())
            clin_list.append(batch["clinical"].numpy())
            coh_list.append(batch["cohort_id"].numpy())
            fov_np = batch["fov_id"].numpy()
            fov_list.append(fov_np)

            cmask = sample_whole_channel_mask(marker_mask, mask_ratio=0.25, generator=gen)
            out_m = model(expr, rel_pos, marker_plm, marker_mask, channel_mask=cmask, marker_ids=marker_ids)
            active = cmask & marker_mask
            if active.sum() > 0:
                pred = out_m["recon_center"][active]
                targ = expr[:, 0, :][active]
                imp_rs.append(_pearson_r(pred, targ))
                imp_mses.append(float(F.mse_loss(pred, targ).item()))
                # Collect per-FOV predictions for FOV-level bootstrap CI
                pred_full = out_m["recon_center"].detach().cpu().numpy()
                targ_full = expr[:, 0, :].detach().cpu().numpy()
                act_np = active.detach().cpu().numpy()
                for bi in range(len(fov_np)):
                    fid = int(fov_np[bi])
                    m_bi = act_np[bi]
                    if m_bi.any():
                        fov_preds.setdefault(fid, []).append(pred_full[bi, m_bi])
                        fov_targs.setdefault(fid, []).append(targ_full[bi, m_bi])

        fov_r_map: dict[int, float] = {}
        for fid in fov_preds:
            p_f = np.concatenate(fov_preds[fid])
            t_f = np.concatenate(fov_targs[fid])
            if len(p_f) >= 5 and np.std(p_f) > 1e-8 and np.std(t_f) > 1e-8:
                fov_r_map[fid] = float(np.corrcoef(p_f, t_f)[0, 1])

        return {
            "center_embed": np.concatenate(c_embs, axis=0),
            "niche_embed": np.concatenate(n_embs, axis=0),
            "cell_type": np.concatenate(ct_list, axis=0),
            "subtype": np.concatenate(sub_list, axis=0),
            "compartment": np.concatenate(comp_list, axis=0),
            "clinical": np.concatenate(clin_list, axis=0),
            "cohort_id": np.concatenate(coh_list, axis=0),
            "fov_id": np.concatenate(fov_list, axis=0),
            "imputation_r": float(np.mean(imp_rs)) if imp_rs else 0.0,
            "imputation_mse": float(np.mean(imp_mses)) if imp_mses else 0.0,
            "fov_imputation_r": fov_r_map,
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
    results["_val_fov_id"] = va["fov_id"]
    results["_fov_imputation_r"] = va["fov_imputation_r"]
    # Compute 1000-resample FOV-level bootstrap 95% CI for imputation_r when >= 3 FOVs
    fov_vals = list(va["fov_imputation_r"].values())
    if len(fov_vals) >= 3:
        rng_b = np.random.default_rng(123)
        arr_f = np.asarray(fov_vals, dtype=np.float64)
        boots = rng_b.choice(arr_f, size=(1000, len(arr_f)), replace=True).mean(axis=1)
        results["imputation_r_fov_mean"] = float(arr_f.mean())
        results["imputation_r_ci95_lo"] = float(np.percentile(boots, 2.5))
        results["imputation_r_ci95_hi"] = float(np.percentile(boots, 97.5))
        results["n_val_fovs"] = len(fov_vals)
    return results


@torch.no_grad()
def evaluate_heldout_proteins(
    model: SpatialCLKDModel,
    shard_dir: Path,
    cohort_name: str,
    vocab: MarkerVocabulary,
    device: torch.device,
    heldout_markers: list[str],
    k_neighbors: int = 24,
    max_eval_cells: int = 2000,
    batch_size: int = 128,
) -> dict[str, Any]:
    """True zero-shot unseen-protein test: mask ONLY proteins never seen during training."""
    model.eval()
    heldout_set = {canonicalize_marker(m) for m in heldout_markers}
    ds = SingleCellNicheDataset(
        shard_dir=shard_dir,
        cohorts=[cohort_name],
        split="val",
        vocab=vocab,
        k_neighbors=k_neighbors,
        max_cells_per_cohort=max_eval_cells,
        seed=999,
    )
    if len(ds) == 0 or not ds.cohort_data:
        return {"heldout_r_mean": 0.0, "seen_r_mean": 0.0, "per_marker_r": {}}

    markers = [canonicalize_marker(m) for m in ds.cohort_data[0]["markers"]]
    heldout_idx = [i for i, m in enumerate(markers) if m in heldout_set]
    seen_idx = [i for i, m in enumerate(markers) if m not in heldout_set]
    if not heldout_idx or len(seen_idx) < 3:
        return {"heldout_r_mean": 0.0, "seen_r_mean": 0.0, "per_marker_r": {}}

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_niche_batch)
    preds_ho, targs_ho = [], []
    preds_seen_list, targs_seen_list = [], []
    gen = torch.Generator(device="cpu").manual_seed(777)

    for batch in loader:
        expr = batch["expr"].to(device)
        rel_pos = batch["rel_pos"].to(device)
        marker_plm = batch["marker_plm"].to(device)
        marker_mask = batch["marker_mask"].to(device)
        marker_ids = batch["marker_ids"].to(device)

        # Mask ALL held-out proteins simultaneously (never seen in training AND unmeasured at inference)
        cmask_ho = torch.zeros_like(marker_mask)
        cmask_ho[:, heldout_idx] = True
        out_ho = model(expr, rel_pos, marker_plm, marker_mask, channel_mask=cmask_ho, marker_ids=marker_ids)
        preds_ho.append(out_ho["recon_center"][:, heldout_idx].cpu().numpy())
        targs_ho.append(expr[:, 0, heldout_idx].cpu().numpy())

        # Also evaluate standard 25% masking on ONLY seen markers (while still masking heldout!)
        cmask_s = sample_whole_channel_mask(marker_mask, mask_ratio=0.25, generator=gen)
        cmask_s[:, heldout_idx] = True
        seen_masked = cmask_s.clone()
        seen_masked[:, heldout_idx] = False
        out_s = model(expr, rel_pos, marker_plm, marker_mask, channel_mask=cmask_s, marker_ids=marker_ids)
        active_s = seen_masked & marker_mask
        if active_s.sum() > 0:
            preds_seen_list.append(out_s["recon_center"][active_s].cpu().numpy())
            targs_seen_list.append(expr[:, 0, :][active_s].cpu().numpy())

    p_ho = np.concatenate(preds_ho, axis=0)  # [N, H]
    t_ho = np.concatenate(targs_ho, axis=0)  # [N, H]
    per_marker: dict[str, float] = {}
    for j, midx in enumerate(heldout_idx):
        mname = markers[midx]
        pj, tj = p_ho[:, j], t_ho[:, j]
        if np.std(pj) > 1e-8 and np.std(tj) > 1e-8:
            per_marker[mname] = float(np.corrcoef(pj, tj)[0, 1])
        else:
            per_marker[mname] = 0.0

    ho_mean_r = float(np.mean(list(per_marker.values()))) if per_marker else 0.0
    ho_pooled_r = float(np.corrcoef(p_ho.reshape(-1), t_ho.reshape(-1))[0, 1]) if p_ho.size > 2 else 0.0
    ho_mse = float(np.mean((p_ho - t_ho) ** 2))
    seen_r = 0.0
    if preds_seen_list:
        ps = np.concatenate(preds_seen_list)
        ts = np.concatenate(targs_seen_list)
        if np.std(ps) > 1e-8 and np.std(ts) > 1e-8:
            seen_r = float(np.corrcoef(ps, ts)[0, 1])

    return {
        "n_heldout_tested": len(heldout_idx),
        "heldout_markers_tested": [markers[i] for i in heldout_idx],
        "heldout_r_mean": ho_mean_r,
        "heldout_r_pooled": ho_pooled_r,
        "heldout_mse": ho_mse,
        "seen_r_pooled": seen_r,
        "per_marker_r": per_marker,
    }


def _knn_lisi_score(x: np.ndarray, labels: np.ndarray, k: int = 30) -> float:
    """Normalized inverse Simpson index (LISI) in k-NN graph: 1.0 = max diversity, 0.0 = pure single class."""
    uniq = np.unique(labels)
    n_classes = len(uniq)
    if n_classes < 2 or len(x) <= k + 1:
        return 0.0
    nn_model = NearestNeighbors(n_neighbors=min(k + 1, len(x)), metric="cosine").fit(x)
    _, idx = nn_model.kneighbors(x)
    nbr_labels = labels[idx[:, 1:]]  # exclude self
    lisis = []
    for row in nbr_labels:
        _, counts = np.unique(row, return_counts=True)
        probs = counts / float(len(row))
        simpson = float(np.sum(probs ** 2))
        lisi = 1.0 / max(simpson, 1e-8)
        lisis.append((lisi - 1.0) / float(n_classes - 1))
    return float(np.clip(np.mean(lisis), 0.0, 1.0))


def _batch_integration_summary(evals: dict[str, dict[str, Any]]) -> dict[str, float]:
    xs, ys, cs = [], [], []
    for res in evals.values():
        if "_val_embed" in res:
            n = min(600, len(res["_val_embed"]))
            xs.append(res["_val_embed"][:n])
            ys.append(res["_val_cell_type"][:n])
            cs.append(res["_val_cohort_id"][:n])
    if len(xs) < 2:
        return {
            "bio_asw": 0.0,
            "batch_mixing": 0.0,
            "batch_integration": 0.0,
            "scib_ilisi": 0.0,
            "scib_clisi": 0.0,
            "scib_overall": 0.0,
        }
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    c = np.concatenate(cs, axis=0)
    bio_asw = 0.0
    scib_clisi = 0.0
    valid = y >= 0
    if valid.sum() >= 30 and len(np.unique(y[valid])) >= 2:
        bio_asw = 0.5 * (float(silhouette_score(x[valid], y[valid], metric="cosine")) + 1.0)
        # cLISI purity: 1 - normalized label diversity in kNN (higher = purer cell-type neighborhoods)
        scib_clisi = 1.0 - _knn_lisi_score(x[valid], y[valid], k=30)
    batch_mix = 0.0
    scib_ilisi = 0.0
    if len(np.unique(c)) >= 2:
        raw_b = float(silhouette_score(x, c, metric="cosine"))
        batch_mix = float(max(0.0, 1.0 - abs(raw_b)))
        scib_ilisi = _knn_lisi_score(x, c, k=30)
    bio_comb = 0.5 * (bio_asw + scib_clisi)
    batch_comb = 0.5 * (batch_mix + scib_ilisi)
    return {
        "bio_asw": bio_asw,
        "batch_mixing": batch_mix,
        "batch_integration": 0.5 * (bio_asw + batch_mix),
        "scib_ilisi": scib_ilisi,
        "scib_clisi": scib_clisi,
        "scib_overall": 0.6 * bio_comb + 0.4 * batch_comb,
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
    ablation_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 4-stage continual learning (or joint_oracle) & 6-task benchmark.

    Optional `ablation_cfg` keys allow clean factorial component ablations and baselines:
      - use_vmd (bool), use_svd_kd (bool), use_full_kd (bool), use_orth (bool),
        use_jepa (bool), use_xmodal_esm2 (bool), use_ewc (bool), use_gpm (bool),
        replay_ratio (float), plm_mode ("esm2" | "random" | "learned"),
        exclude_train_markers (list[str] | None), oracle_epochs (int | None),
        save_checkpoint (bool, default True).
    """
    cfg = dict(ablation_cfg or {})
    run_name, method, eff_rank = parse_method_spec(method_spec, kd_rank)
    is_full_family = method in ("spatial_cl_kd", "spatial_cl_kd_v2", "spatial_cl_kd_t", "spec_cl")

    # Resolve component switches (100% backward compatible when ablation_cfg is None)
    use_vmd = bool(cfg.get("use_vmd", is_full_family))
    use_overlap_gated_vmd = bool(cfg.get("use_overlap_gated_vmd", False))
    mask_teacher_to_hist = bool(cfg.get("mask_teacher_to_hist", False))
    vmd_absent_only = bool(cfg.get("vmd_absent_only", False))
    gate_tau_low = float(cfg.get("gate_tau_low", 0.15))
    gate_tau_high = float(cfg.get("gate_tau_high", 0.35))
    use_svd_kd = bool(cfg.get("use_svd_kd", method == "low_rank_kd" or is_full_family))
    use_full_kd = bool(cfg.get("use_full_kd", method == "full_rank_kd"))
    use_orth = bool(cfg.get("use_orth", is_full_family))
    use_jepa = bool(cfg.get("use_jepa", is_full_family))
    use_xmodal_esm2 = bool(
        cfg.get("use_xmodal_esm2", method in ("cross_modal_esm2", "joint_oracle") or is_full_family)
    )
    use_ewc = bool(cfg.get("use_ewc", method == "ewc"))
    use_gpm = bool(cfg.get("use_gpm", method == "gpm"))
    replay_ratio = float(cfg.get("replay_ratio", 0.05 if method == "er_replay" else 0.0))
    plm_mode = str(cfg.get("plm_mode", "esm2"))
    exclude_train_markers: list[str] | None = cfg.get("exclude_train_markers")
    save_checkpoint = bool(cfg.get("save_checkpoint", True))
    needs_prev_teacher = use_vmd or use_overlap_gated_vmd or use_svd_kd or use_full_kd or use_orth
    stage_gate_history: list[dict[str, Any]] = []

    if low_rank_backbone is None:
        low_rank_backbone = bool(
            cfg.get("low_rank_backbone", method in ("low_rank_kd",) or is_full_family)
        )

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
    # Pre-register all markers across shards so random/learned modes cover unseen test proteins cleanly
    for npz_p in sorted(shard_dir.glob("*_val.npz")):
        try:
            with np.load(npz_p, allow_pickle=False) as zf:
                if "markers" in zf:
                    vocab.register_many([str(m) for m in zf["markers"].tolist()])
        except Exception:
            pass
    if plm_mode == "random":
        randomize_vocab_embeddings(vocab, seed=seed + 7001)

    model = SpatialCLKDModel(
        plm_dim=640,
        d_model=d_model,
        depth=depth,
        num_heads=num_heads,
        low_rank=low_rank_backbone,
        rank_ratio=0.5,
        student_t_head=(method == "spatial_cl_kd_t"),
        abundance_residual=(method == "spatial_cl_kd_v2"),
        learned_marker_vocab_size=512 if plm_mode == "learned" else None,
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
    gpm = GradientProjectionMemory(threshold=float(cfg.get("gpm_threshold", 0.92)), max_rank=eff_rank)

    # Zero-replay marker bank: stores ONLY protein semantic vectors + canonical IDs of prior stages (0 raw cells!)
    historical_marker_bank: dict[str, tuple[int, np.ndarray]] = {}
    replay_subsets: list[Subset] = []

    prev_teacher: SpatialCLKDModel | None = None
    ema_teacher: EMATeacher | None = (
        EMATeacher(model, momentum=0.994).to(device) if use_jepa else None
    )

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    # Build stage schedule (joint_oracle pools all 6 training cohorts into 1 offline stage)
    stage_defs = CONTINUAL_STAGES if custom_stages is None else custom_stages
    if method == "joint_oracle":
        all_train_cohorts = [c for st in stage_defs for c in st["cohorts"]]
        oracle_ep = int(cfg.get("oracle_epochs") or epochs_per_stage)
        schedule = [
            {
                "stage_id": 1,
                "name": "joint_all_6_cohorts",
                "cohorts": all_train_cohorts,
                "epochs": oracle_ep,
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
            exclude_markers=exclude_train_markers,
            include_markers=stage.get("include_markers"),
            fov_whitelist=stage.get("fov_whitelist"),
        )
        if plm_mode == "random":
            # Ensure any newly encountered markers are also pure random unit vectors
            randomize_vocab_embeddings(vocab, seed=seed + 7001)
            for cd in ds_train.cohort_data:
                _, cd["marker_plm"] = vocab.encode_markers(cd["markers"])

        effective_ds = ConcatDataset([ds_train, *replay_subsets]) if replay_subsets else ds_train
        train_loader = DataLoader(
            effective_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_niche_batch,
            drop_last=len(effective_ds) >= batch_size,
        )
        stage_only_loader = DataLoader(
            ds_train,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_niche_batch,
            drop_last=False,
        )

        # Snapshot historical marker ESM-2 matrix + canonical IDs for zero-replay cross-panel VMD
        hist_plm_tensor: torch.Tensor | None = None
        hist_ids_tensor: torch.Tensor | None = None
        vmd_plm_tensor: torch.Tensor | None = None
        vmd_ids_tensor: torch.Tensor | None = None
        curr_stage_markers = {m for cd in ds_train.cohort_data for m in cd["markers"]}
        if historical_marker_bank:
            ids_arr = np.asarray([v[0] for v in historical_marker_bank.values()], dtype=np.int64)
            vec_arr = np.stack([v[1] for v in historical_marker_bank.values()], axis=0).astype(np.float32)
            hist_ids_tensor = torch.from_numpy(ids_arr).to(device)  # [M_hist]
            hist_plm_tensor = torch.from_numpy(vec_arr).to(device)  # [M_hist, 640]
            if vmd_absent_only:
                absent_items = [
                    v for m, v in historical_marker_bank.items() if m not in curr_stage_markers
                ]
                if absent_items:
                    vmd_ids_tensor = torch.from_numpy(
                        np.asarray([v[0] for v in absent_items], dtype=np.int64)
                    ).to(device)
                    vmd_plm_tensor = torch.from_numpy(
                        np.stack([v[1] for v in absent_items], axis=0).astype(np.float32)
                    ).to(device)
            else:
                vmd_ids_tensor = hist_ids_tensor
                vmd_plm_tensor = hist_plm_tensor

        # Compute overlap-gated VMD weight & adaptive teacher-free GPM engagement
        stage_vmd_weight = 0.50 if use_vmd else 0.0
        stage_gpm_active = use_gpm
        if use_overlap_gated_vmd and historical_marker_bank:
            curr_markers = {m for cd in ds_train.cohort_data for m in cd["markers"]}
            hist_markers = set(historical_marker_bank.keys())
            rho_t = len(curr_markers & hist_markers) / float(max(1, len(curr_markers)))
            g_t = float(np.clip((rho_t - gate_tau_low) / max(1e-6, gate_tau_high - gate_tau_low), 0.0, 1.0))
            stage_vmd_weight = 0.50 * g_t
            stage_gpm_active = bool(use_gpm or (g_t < 0.5))
            stage_gate_history.append({
                "stage_id": int(stage["stage_id"]),
                "stage_name": str(stage["name"]),
                "n_curr_markers": len(curr_markers),
                "n_shared_with_hist": len(curr_markers & hist_markers),
                "rho_t": round(rho_t, 4),
                "vmd_gate": round(g_t, 4),
                "gpm_active": stage_gpm_active,
            })

        # Panel-routed low-rank stage adapters (SPEC-CL / LoRA-Adapter CL baseline)
        active_stage_idx: int | None = None
        use_adapters = bool(cfg.get("use_adapters", method in ("spec_cl", "adapter_cl")))
        if use_adapters:
            # In pure adapter_cl (LoRA/Adapter CL), freeze backbone after Stage 1 and only train new stage adapter
            if method == "adapter_cl" and stage["stage_id"] > 1:
                for pname, p in model.named_parameters():
                    if not pname.startswith("adapter_bank."):
                        p.requires_grad_(False)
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
                marker_ids = batch["marker_ids"].to(device)

                cmask = sample_whole_channel_mask(marker_mask, mask_ratio=0.25)
                cell_mask = torch.rand(expr.shape[:2], device=device) < 0.20
                cell_mask[:, 0] = False

                prev_out = None
                if prev_teacher is not None:
                    t_mask = marker_mask
                    if mask_teacher_to_hist and hist_ids_tensor is not None:
                        # Mask out brand-new Stage-t markers unseen by frozen teacher M_{t-1}
                        # (critical for backbones with learned per-protein ID embeddings).
                        in_hist = torch.isin(marker_ids, hist_ids_tensor)
                        cand_mask = marker_mask & in_hist
                        has_shared = cand_mask.any(dim=-1, keepdim=True)
                        t_mask = torch.where(has_shared, cand_mask, marker_mask)
                    with torch.no_grad():
                        prev_out = prev_teacher(expr, rel_pos, marker_plm, t_mask, marker_ids=marker_ids)

                ema_out = None
                if ema_teacher is not None:
                    with torch.no_grad():
                        ema_out = ema_teacher.model(
                            expr,
                            rel_pos,
                            marker_plm,
                            marker_mask,
                            active_stage_idx=active_stage_idx,
                            marker_ids=marker_ids,
                        )

                with torch.amp.autocast(device_type=autocast_device, dtype=amp_dtype, enabled=use_amp):
                    out = model(
                        expr,
                        rel_pos,
                        marker_plm,
                        marker_mask,
                        channel_mask=cmask,
                        cell_mask=cell_mask if use_jepa else None,
                        active_stage_idx=active_stage_idx,
                        marker_ids=marker_ids,
                    )

                    # Core Task 1: Whole-channel masked protein imputation loss
                    active = cmask & marker_mask
                    if active.sum() > 0:
                        if method == "spatial_cl_kd_t":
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

                    if use_xmodal_esm2 and plm_mode != "learned":
                        loss = loss + 0.30 * xmodal_kd(out["plm_pred"], marker_plm, marker_mask)

                    if use_ewc:
                        loss = loss + 40.0 * ewc.penalty(model)

                    if prev_out is not None:
                        if use_full_kd:
                            loss = loss + 0.50 * (
                                comp_kd(out["center_embed"], prev_out["center_embed"])
                                + 0.5 * comp_kd(out["niche_embed"], prev_out["niche_embed"])
                            )
                        if use_svd_kd:
                            l_c, lr_logs = lr_kd(out["center_embed"], prev_out["center_embed"])
                            l_n, _ = lr_kd(out["niche_embed"], prev_out["niche_embed"])
                            stage_ranks.append(lr_logs.get("lr_rank", float(eff_rank)))
                            loss = loss + 0.45 * (l_c + 0.5 * l_n)
                        if use_orth:
                            l_orth = subspace_bank.orthogonal_preservation_loss(
                                out["center_embed"], prev_out["center_embed"]
                            )
                            loss = loss + 0.35 * l_orth
                        if stage_vmd_weight > 1e-6 and vmd_plm_tensor is not None:
                            n_q = min(24, vmd_plm_tensor.shape[0])
                            q_idx = torch.randperm(vmd_plm_tensor.shape[0], device=device)[:n_q]
                            q_plm = vmd_plm_tensor[q_idx]
                            q_ids = vmd_ids_tensor[q_idx] if vmd_ids_tensor is not None else None
                            if method == "spatial_cl_kd_t":
                                with torch.no_grad():
                                    t_mu, t_sig, _ = prev_teacher.decode_query_markers(
                                        prev_out["center_embed"], prev_out["niche_embed"], q_plm, query_marker_ids=q_ids
                                    )
                                    inv_sig = (1.0 / t_sig.float().clamp_min(0.05)).clamp_max(20.0)
                                    conf_w = inv_sig / (inv_sig.mean() + 1e-6)
                                s_mu, s_sig, _ = model.decode_query_markers(
                                    out["center_embed"], out["niche_embed"], q_plm, query_marker_ids=q_ids
                                )
                                per_elem = F.smooth_l1_loss(s_mu.float(), t_mu.float(), reduction="none")
                                sig_align = F.smooth_l1_loss(torch.log(s_sig.float()), torch.log(t_sig.float()))
                                loss = loss + stage_vmd_weight * (conf_w * per_elem).mean() + 0.05 * sig_align
                            else:
                                with torch.no_grad():
                                    t_vpred = prev_teacher.decode_query_markers(
                                        prev_out["center_embed"], prev_out["niche_embed"], q_plm, query_marker_ids=q_ids
                                    )
                                s_vpred = model.decode_query_markers(
                                    out["center_embed"], out["niche_embed"], q_plm, query_marker_ids=q_ids
                                )
                                loss = loss + stage_vmd_weight * F.smooth_l1_loss(s_vpred, t_vpred)

                    if ema_out is not None and use_jepa:
                        if cell_mask.sum() > 0:
                            s_j = F.normalize(out["jepa_pred"][cell_mask].float(), dim=-1)
                            t_j = F.normalize(ema_out["cell_tokens"][cell_mask].detach().float(), dim=-1)
                            loss = loss + 0.20 * (1.0 - (s_j * t_j).sum(dim=-1)).mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if stage_gpm_active:
                    gpm.project_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                if ema_teacher is not None:
                    ema_teacher.update(model)
                stage_losses.append(float(loss.detach().item()))

        # Record canonical marker ESM-2 vectors + IDs from this stage (zero raw data!)
        for cd in ds_train.cohort_data:
            for m_name, m_id, m_vec in zip(cd["markers"], cd["marker_ids"], cd["marker_plm"]):
                historical_marker_bank[m_name] = (int(m_id), m_vec)

        if replay_ratio > 0.0:
            n_keep = max(32, int(round(len(ds_train) * replay_ratio)))
            rng_rep = np.random.default_rng(seed + stage["stage_id"] * 97)
            rep_idx = rng_rep.choice(len(ds_train), size=min(n_keep, len(ds_train)), replace=False).tolist()
            replay_subsets.append(Subset(ds_train, rep_idx))

        if use_ewc:
            ewc.consolidate(model, stage_only_loader, device)

        if use_gpm or use_overlap_gated_vmd:
            gpm.update(model, stage_only_loader, device)

        if use_orth:
            model.eval()
            collected = []
            with torch.no_grad():
                for b_idx, batch in enumerate(stage_only_loader):
                    if b_idx >= 16:
                        break
                    out = model(
                        batch["expr"].to(device),
                        batch["rel_pos"].to(device),
                        batch["marker_plm"].to(device),
                        batch["marker_mask"].to(device),
                        active_stage_idx=active_stage_idx,
                        marker_ids=batch["marker_ids"].to(device),
                    )
                    collected.append(out["center_embed"].cpu())
            if collected:
                subspace_bank.update(torch.cat(collected, dim=0))

        if needs_prev_teacher:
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
    last_stage_cohorts = set(stage_defs[-1]["cohorts"]) if method != "joint_oracle" else set()
    bwt_imp_vals = [
        final_cohorts[c]["imputation_r"] - first_seen_imp[c]
        for c in first_seen_imp
        if c in final_cohorts and c not in last_stage_cohorts
    ]
    bwt_ct_vals = [
        final_cohorts[c]["cell_type_f1"] - first_seen_ct[c]
        for c in first_seen_ct
        if c in final_cohorts and "cell_type_f1" in final_cohorts[c] and c not in last_stage_cohorts
    ]

    # Forward transfer (FWT): improvement on permanently unseen ZERO_SHOT_COHORT from stage 1 -> final stage
    stage1_zs = stage_records[0].get("zero_shot_skin", {})
    zs = final_stage.get("zero_shot_skin", {})
    fwt_zs_imp = float(zs.get("imputation_r", 0.0)) - float(stage1_zs.get("imputation_r", 0.0))
    fwt_zs_ct = float(zs.get("cell_type_f1", 0.0)) - float(stage1_zs.get("cell_type_f1", 0.0))

    # Optional true held-out-protein evaluation (for proteins completely excluded from ALL training stages)
    heldout_eval: dict[str, Any] = {}
    if exclude_train_markers and (shard_dir / f"{ZERO_SHOT_COHORT}_val.npz").exists():
        if plm_mode == "random":
            randomize_vocab_embeddings(vocab, seed=seed + 7001)
        heldout_eval = evaluate_heldout_proteins(
            model=model,
            shard_dir=shard_dir,
            cohort_name=ZERO_SHOT_COHORT,
            vocab=vocab,
            device=device,
            heldout_markers=exclude_train_markers,
            k_neighbors=k_neighbors,
            max_eval_cells=max_eval_cells,
            batch_size=max(64, batch_size),
        )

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
    bi_dict = final_stage["batch_integration"]
    batch_int_score = float(bi_dict["batch_integration"])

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
        "plm_mode": plm_mode,
        "params_m": float(model.parameter_count() / 1e6),
        "kd_rank": eff_rank,
        "low_rank_backbone": low_rank_backbone,
        "elapsed_sec": elapsed_s,
        "peak_vram_mb": peak_vram_mb,
        "zs_skin_ct_f1": zs_ct_f1,
        "zs_skin_imp_r": zs_imp_r,
        "zs_skin_imp_r_ci95": [
            float(zs.get("imputation_r_ci95_lo", zs_imp_r)),
            float(zs.get("imputation_r_ci95_hi", zs_imp_r)),
        ],
        "zs_skin_groups_f1": zs_clin_f1,
        "seen_ct_f1_mean": seen_ct_mean,
        "seen_imp_r_mean": seen_imp_mean,
        "breast_subtype2_f1": float(breast_sub),
        "brain_treatment_f1": float(brain_tx),
        "bwt_imp_r": bwt_imp,
        "bwt_ct_f1": bwt_ct,
        "fwt_zs_imp_r": fwt_zs_imp,
        "fwt_zs_ct_f1": fwt_zs_ct,
        "batch_integration": batch_int_score,
        "scib_bio_asw": float(bi_dict.get("bio_asw", 0.0)),
        "scib_batch_asw": float(bi_dict.get("batch_mixing", 0.0)),
        "scib_ilisi": float(bi_dict.get("scib_ilisi", 0.0)),
        "scib_clisi": float(bi_dict.get("scib_clisi", 0.0)),
        "scib_overall": float(bi_dict.get("scib_overall", 0.0)),
        "composite_score": float(composite),
        "ablation_flags": {
            "use_vmd": use_vmd,
            "use_overlap_gated_vmd": use_overlap_gated_vmd,
            "use_svd_kd": use_svd_kd,
            "use_full_kd": use_full_kd,
            "use_orth": use_orth,
            "use_jepa": use_jepa,
            "use_xmodal_esm2": use_xmodal_esm2,
            "use_ewc": use_ewc,
            "use_gpm": use_gpm,
            "replay_ratio": replay_ratio,
        },
        "stage_gate_history": stage_gate_history,
        "heldout_protein_eval": heldout_eval,
    }

    if save_checkpoint:
        torch.save({"state_dict": model.state_dict(), "summary": summary}, run_dir / "final_checkpoint.pt")
    report = {"summary": summary, "stages": stage_records}
    with (run_dir / "report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
