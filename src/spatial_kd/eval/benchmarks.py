"""Unified spatial biology benchmark suite (ID + Leave-Dataset-Out generalization)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader

from spatial_kd.distillation.losses import effective_rank


def _pearson_r_batch(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.float().reshape(-1)
    t = target.float().reshape(-1)
    if p.numel() < 2:
        return 0.0
    p = p - p.mean()
    t = t - t.mean()
    denom = (p.norm() * t.norm()).clamp_min(1e-8)
    return float(((p * t).sum() / denom).item())


@torch.no_grad()
def extract_split_features(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mask_fraction: float = 0.25,
    seed: int = 123,
) -> dict[str, Any]:
    """Extract frozen tissue embeddings and evaluate masked marker imputation."""
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    embeds: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    cohorts: list[np.ndarray] = []
    imputation_rs: list[float] = []
    imputation_mses: list[float] = []
    total_samples = 0

    t0 = time.perf_counter()
    for batch in loader:
        images = batch["images"].to(device)
        marker_plm = batch["marker_plm"].to(device)
        marker_mask = batch["marker_mask"].to(device)
        bsz, m, _, _ = images.shape
        total_samples += bsz

        # 1. Clean embedding extraction (for cell/niche probing & batch integration)
        out_clean = model(images, marker_plm, marker_mask, token_mask=None)
        embeds.append(out_clean["tissue_embed"].detach().cpu().numpy())
        labels.append(batch["niche_labels"].numpy())
        cohorts.append(batch["cohort_ids"].numpy())

        # 2. Masked marker imputation (mask ~25% of valid marker channels entirely)
        num_s = model.tokenizer.num_spatial_tokens
        chan_rand = torch.rand((bsz, m), generator=gen).to(device)
        masked_chans = (chan_rand < mask_fraction) & marker_mask
        # Ensure at least 1 channel masked when M >= 2
        for i in range(bsz):
            valid_idx = torch.where(marker_mask[i])[0]
            if valid_idx.numel() >= 2 and masked_chans[i].sum() == 0:
                masked_chans[i, valid_idx[0]] = True
        token_mask = masked_chans.unsqueeze(-1).expand(bsz, m, num_s)

        out_masked = model(images, marker_plm, marker_mask, token_mask=token_mask)
        target_patches = model.tokenizer.patchify(images)
        active = token_mask & marker_mask.unsqueeze(-1)
        if active.sum() > 0:
            pred_vals = out_masked["recon_patches"][active]
            targ_vals = target_patches[active]
            imputation_rs.append(_pearson_r_batch(pred_vals, targ_vals))
            imputation_mses.append(float(torch.mean((pred_vals - targ_vals) ** 2).item()))

    elapsed = max(time.perf_counter() - t0, 1e-6)
    x = np.concatenate(embeds, axis=0)
    y = np.concatenate(labels, axis=0)
    c = np.concatenate(cohorts, axis=0)

    return {
        "embeddings": x,
        "labels": y,
        "cohorts": c,
        "imputation_pearson_r": float(np.mean(imputation_rs)) if imputation_rs else 0.0,
        "imputation_mse": float(np.mean(imputation_mses)) if imputation_mses else 0.0,
        "eff_rank": effective_rank(torch.from_numpy(x)),
        "patches_per_sec": float(total_samples / elapsed),
    }


def _safe_linear_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> tuple[float, float]:
    """Return (linear_probe_macro_f1, knn_macro_f1); returns 0.0 if unlabeled."""
    tr_ok = y_train >= 0
    ev_ok = y_eval >= 0
    if tr_ok.sum() < 10 or ev_ok.sum() < 4:
        return 0.0, 0.0
    if len(np.unique(y_train[tr_ok])) < 2 or len(np.unique(y_eval[ev_ok])) < 2:
        return 0.0, 0.0

    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_train[tr_ok])
    xev = scaler.transform(x_eval[ev_ok])

    clf = LogisticRegression(max_iter=500, C=1.0)
    clf.fit(xtr, y_train[tr_ok])
    pred_lr = clf.predict(xev)
    f1_lr = float(f1_score(y_eval[ev_ok], pred_lr, average="macro"))

    k = min(5, max(1, int(tr_ok.sum() // 5)))
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine")
    knn.fit(xtr, y_train[tr_ok])
    pred_knn = knn.predict(xev)
    f1_knn = float(f1_score(y_eval[ev_ok], pred_knn, average="macro"))
    return f1_lr, f1_knn


def _safe_batch_integration(x: np.ndarray, labels: np.ndarray, cohorts: np.ndarray) -> dict[str, float]:
    """Compute biological silhouette (higher better) and cohort batch mixing (higher better)."""
    bio_asw = 0.0
    batch_mixing = 0.0
    valid = labels >= 0
    if valid.sum() >= 10 and len(np.unique(labels[valid])) >= 2:
        raw_bio = float(silhouette_score(x[valid], labels[valid], metric="cosine"))
        bio_asw = 0.5 * (raw_bio + 1.0)  # rescale [-1, 1] -> [0, 1]

    if len(x) >= 10 and len(np.unique(cohorts)) >= 2:
        raw_batch = float(silhouette_score(x, cohorts, metric="cosine"))
        # Ideal batch mixing has cohort silhouette near 0 (not separable by cohort)
        batch_mixing = float(max(0.0, 1.0 - abs(raw_batch)))

    return {
        "bio_asw": bio_asw,
        "batch_mixing": batch_mixing,
        "batch_integration": 0.5 * (bio_asw + batch_mixing),
    }


def compute_composite_score(metrics: dict[str, float]) -> float:
    """Weighted selection score prioritizing unseen Leave-Dataset-Out generalization."""
    ldo_f1 = metrics.get("ldo_linear_f1", 0.0)
    id_f1 = metrics.get("id_linear_f1", 0.0)
    imp_r = max(0.0, metrics.get("ldo_imputation_r", 0.0))
    batch_int = metrics.get("batch_integration", 0.0)
    # Efficiency bonus favors <= 5M parameter compact models
    params_m = max(metrics.get("params_m", 1.0), 0.1)
    eff_bonus = float(min(1.0, 2.0 / (1.0 + params_m)))
    return (
        0.30 * ldo_f1
        + 0.25 * imp_r
        + 0.20 * batch_int
        + 0.15 * id_f1
        + 0.10 * eff_bonus
    )


def evaluate_foundation_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_id_loader: DataLoader,
    test_ldo_loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Run full 5-axis benchmark (ID + LDO linear probe, kNN, imputation, batch integration, speed)."""
    tr_feat = extract_split_features(model, train_loader, device, seed=101)
    id_feat = extract_split_features(model, val_id_loader, device, seed=102)
    ldo_feat = extract_split_features(model, test_ldo_loader, device, seed=103)

    id_lr_f1, id_knn_f1 = _safe_linear_probe(
        tr_feat["embeddings"], tr_feat["labels"], id_feat["embeddings"], id_feat["labels"]
    )
    ldo_lr_f1, ldo_knn_f1 = _safe_linear_probe(
        tr_feat["embeddings"], tr_feat["labels"], ldo_feat["embeddings"], ldo_feat["labels"]
    )

    all_x = np.concatenate([id_feat["embeddings"], ldo_feat["embeddings"]], axis=0)
    all_y = np.concatenate([id_feat["labels"], ldo_feat["labels"]], axis=0)
    all_c = np.concatenate([id_feat["cohorts"], ldo_feat["cohorts"]], axis=0)
    batch_metrics = _safe_batch_integration(all_x, all_y, all_c)

    params_m = float(sum(p.numel() for p in model.parameters()) / 1e6)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else 0.0
    )

    results: dict[str, float] = {
        "id_linear_f1": id_lr_f1,
        "id_knn_f1": id_knn_f1,
        "ldo_linear_f1": ldo_lr_f1,
        "ldo_knn_f1": ldo_knn_f1,
        "id_imputation_r": id_feat["imputation_pearson_r"],
        "ldo_imputation_r": ldo_feat["imputation_pearson_r"],
        "ldo_imputation_mse": ldo_feat["imputation_mse"],
        "bio_asw": batch_metrics["bio_asw"],
        "batch_mixing": batch_metrics["batch_mixing"],
        "batch_integration": batch_metrics["batch_integration"],
        "eff_rank_ldo": ldo_feat["eff_rank"],
        "params_m": params_m,
        "patches_per_sec": ldo_feat["patches_per_sec"],
        "peak_vram_mb": peak_vram_mb,
    }
    results["composite_score"] = compute_composite_score(results)
    return results
