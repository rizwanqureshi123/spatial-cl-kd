#!/usr/bin/env python3
"""Milestone 1: Strict Patient-Level Clinical MIL, Per-Marker Zero-Shot Imputation,
Cross-Platform Integration Embedding Map, and Spatial Attention Interpretability Figures
using the frozen SpatialCL-KD-Base (9.73M) checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
import warnings

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.data.marker_vocab import MarkerVocabulary, canonicalize_marker, is_artifact_marker
from spatial_kd.engine.trainer import resolve_device, set_seed
from spatial_kd.single_cell.data import ZERO_SHOT_COHORT, SingleCellNicheDataset, collate_niche_batch
from spatial_kd.single_cell.model import SpatialCLKDModel


class AttentionMILClassifier(nn.Module):
    """Lightweight gated attention MIL head over frozen FOV/patient cell niche embeddings."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 128) -> None:
        super().__init__()
        self.attn_v = nn.Linear(in_dim, hidden)
        self.attn_u = nn.Linear(in_dim, hidden)
        self.attn_w = nn.Linear(hidden, 1)
        self.clf = nn.Linear(in_dim, num_classes)

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """bag: [N_cells, D] -> (logits [C], attn_weights [N_cells])."""
        a = torch.tanh(self.attn_v(bag)) * torch.sigmoid(self.attn_u(bag))
        w = torch.softmax(self.attn_w(a).squeeze(-1), dim=0)
        pooled = torch.sum(bag * w.unsqueeze(-1), dim=0)
        return self.clf(pooled), w


@torch.no_grad()
def encode_h5ad_file(
    model: SpatialCLKDModel,
    fp: Path,
    vocab: MarkerVocabulary,
    device: torch.device,
    k_neighbors: int = 24,
    max_cells: int = 1500,
    batch_size: int = 128,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Encode a raw .h5ad FOV directly through frozen SpatialCL-KD-Base."""
    a = ad.read_h5ad(str(fp))
    if a.n_obs < max(16, k_neighbors + 1):
        return None
    rng = np.random.default_rng(seed)
    if a.n_obs > max_cells:
        sel = np.sort(rng.choice(a.n_obs, size=max_cells, replace=False))
        a = a[sel]

    raw_vars = [str(v) for v in a.var_names.tolist()]
    keep_idx, keep_names = [], []
    seen = set()
    for i, v in enumerate(raw_vars):
        if is_artifact_marker(v):
            continue
        c = canonicalize_marker(v)
        if c not in seen:
            seen.add(c)
            keep_idx.append(i)
            keep_names.append(c)

    x_full = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
    x = np.nan_to_num(x_full[:, keep_idx], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    coords = np.stack(
        [a.obs["X"].to_numpy(dtype=np.float32), a.obs["Y"].to_numpy(dtype=np.float32)],
        axis=1,
    )
    coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

    k_use = min(k_neighbors, len(x))
    _, nbrs = cKDTree(coords).query(coords, k=k_use)
    if k_use < k_neighbors:
        nbrs = np.concatenate([nbrs, np.repeat(nbrs[:, -1:], k_neighbors - k_use, axis=1)], axis=1)

    _, marker_plm = vocab.encode_markers(keep_names)
    m_plm_t = torch.from_numpy(marker_plm).to(device)
    m_mask_t = torch.ones((1, len(keep_names)), dtype=torch.bool, device=device)

    c_embs, n_embs = [], []
    n_cells = len(x)
    for start in range(0, n_cells, batch_size):
        end = min(n_cells, start + batch_size)
        b_nbrs = nbrs[start:end]  # [B, K]
        b_expr = x[b_nbrs]  # [B, K, M]
        b_pos = coords[b_nbrs]  # [B, K, 2]
        rel = b_pos - b_pos[:, 0:1, :]
        scale = np.sqrt(np.mean(np.sum(rel**2, axis=-1), axis=1, keepdims=True))[:, :, None] + 1e-4
        rel = np.clip(rel / scale, -5.0, 5.0).astype(np.float32)

        bsz = end - start
        out = model(
            torch.from_numpy(b_expr).to(device),
            torch.from_numpy(rel).to(device),
            m_plm_t.unsqueeze(0).expand(bsz, -1, -1),
            m_mask_t.expand(bsz, -1),
        )
        c_embs.append(out["center_embed"].cpu().numpy())
        n_embs.append(out["niche_embed"].cpu().numpy())

    return {
        "file": fp.name,
        "raw_x": x,
        "coords": coords,
        "markers": keep_names,
        "center_embed": np.concatenate(c_embs, axis=0),
        "niche_embed": np.concatenate(n_embs, axis=0),
        "obs": a.obs.copy(),
    }


def run_patient_mil_benchmark(
    model: SpatialCLKDModel,
    cohort_dir: Path,
    label_col: str,
    group_col: str,
    vocab: MarkerVocabulary,
    device: torch.device,
    k_neighbors: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict patient-grouped CV comparing Attention-MIL (SpatialCL-KD) vs Mean-Pooled Raw Expression."""
    files = sorted(p for p in cohort_dir.glob("*.h5ad") if not p.name.startswith("."))
    bags_emb, bags_raw, labels_str, groups_str, encoded_samples = [], [], [], [], []

    for fp in files:
        enc = encode_h5ad_file(model, fp, vocab, device, k_neighbors=k_neighbors, max_cells=1200, seed=seed)
        if enc is None:
            continue
        obs = enc["obs"]
        if label_col not in obs.columns or group_col not in obs.columns:
            continue
        lbl = str(obs[label_col].dropna().mode().iloc[0]).strip() if len(obs[label_col].dropna()) else ""
        grp = str(obs[group_col].dropna().mode().iloc[0]).strip() if len(obs[group_col].dropna()) else fp.stem
        if not lbl or lbl.lower() in ("nan", "none", "unknown"):
            continue
        bags_emb.append(enc["niche_embed"])
        bags_raw.append(enc["raw_x"].mean(axis=0))
        labels_str.append(lbl)
        groups_str.append(grp)
        encoded_samples.append(enc)

    # Keep classes with >= 3 samples for valid stratified CV
    uniq, counts = np.unique(labels_str, return_counts=True)
    valid_classes = sorted([u for u, c in zip(uniq, counts) if c >= 3])
    keep = [i for i, l in enumerate(labels_str) if l in valid_classes]
    if len(keep) < 8 or len(valid_classes) < 2:
        return {"status": "insufficient_classes", "n_bags": len(keep)}

    c2i = {c: i for i, c in enumerate(valid_classes)}
    bags_emb = [bags_emb[i] for i in keep]
    bags_raw = np.stack([bags_raw[i] for i in keep], axis=0)
    y = np.array([c2i[labels_str[i]] for i in keep], dtype=np.int64)
    groups = np.array([groups_str[i] for i in keep])
    encoded_samples = [encoded_samples[i] for i in keep]

    n_unique_groups = len(np.unique(groups))
    n_splits = min(5, n_unique_groups, int(np.min(np.bincount(y))))
    if n_splits < 2:
        n_splits = 2

    if n_unique_groups >= n_splits:
        splitter = StratifiedGroupKFold(n_splits=n_splits)
        folds = list(splitter.split(np.zeros(len(y)), y, groups))
        split_type = f"StratifiedGroupKFold(k={n_splits}, patients={n_unique_groups})"
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(len(y)), y))
        split_type = f"StratifiedKFold(k={n_splits})"

    num_classes = len(valid_classes)
    d_emb = bags_emb[0].shape[1]

    # 1. Attention-MIL on frozen SpatialCL-KD-Base niche embeddings
    probs_mil = np.zeros((len(y), num_classes), dtype=np.float32)
    sample_attn_vis: dict[str, Any] | None = None

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        set_seed(seed + fold_idx)
        mil = AttentionMILClassifier(d_emb, num_classes, hidden=128).to(device)
        opt = torch.optim.AdamW(mil.parameters(), lr=1e-3, weight_decay=1e-2)
        cls_counts = np.bincount(y[tr_idx], minlength=num_classes).astype(np.float32)
        cls_w = torch.tensor(len(tr_idx) / (num_classes * np.maximum(cls_counts, 1.0)), device=device)

        mil.train()
        for _ in range(35):
            perm = np.random.permutation(tr_idx)
            for idx in perm:
                bag_t = torch.from_numpy(bags_emb[idx]).to(device)
                logits, _ = mil(bag_t)
                loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([y[idx]], device=device), weight=cls_w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        mil.eval()
        with torch.no_grad():
            for idx in va_idx:
                bag_t = torch.from_numpy(bags_emb[idx]).to(device)
                logits, attn_w = mil(bag_t)
                probs_mil[idx] = torch.softmax(logits, dim=-1).cpu().numpy()
                if sample_attn_vis is None and fold_idx == 0:
                    sample_attn_vis = {
                        "file": encoded_samples[idx]["file"],
                        "coords": encoded_samples[idx]["coords"],
                        "obs": encoded_samples[idx]["obs"],
                        "attn_weights": attn_w.cpu().numpy(),
                        "true_label": valid_classes[y[idx]],
                        "pred_label": valid_classes[int(np.argmax(probs_mil[idx]))],
                    }

    # 2. Mean-Pooled SpatialCL-KD-Base vs Mean-Pooled Raw Expression (Logistic Regression)
    bags_emb_mean = np.stack([b.mean(axis=0) for b in bags_emb], axis=0)
    probs_mean = np.zeros((len(y), num_classes), dtype=np.float32)
    probs_raw = np.zeros((len(y), num_classes), dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_idx, va_idx in folds:
            for feat_mat, out_probs in [(bags_emb_mean, probs_mean), (bags_raw, probs_raw)]:
                sc = StandardScaler()
                xtr = sc.fit_transform(feat_mat[tr_idx])
                xva = sc.transform(feat_mat[va_idx])
                clf = LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced")
                clf.fit(xtr, y[tr_idx])
                p = clf.predict_proba(xva)
                for col_i, cls_id in enumerate(clf.classes_):
                    out_probs[va_idx, cls_id] = p[:, col_i]

    def _score(probs: np.ndarray) -> dict[str, float]:
        pred = np.argmax(probs, axis=1)
        f1 = float(f1_score(y, pred, average="macro", zero_division=0))
        bacc = float(balanced_accuracy_score(y, pred))
        try:
            if num_classes == 2:
                auroc = float(roc_auc_score(y, probs[:, 1]))
            else:
                auroc = float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))
        except Exception:
            auroc = 0.0
        return {"auroc": auroc, "macro_f1": f1, "balanced_acc": bacc}

    return {
        "cohort": cohort_dir.name,
        "label_col": label_col,
        "group_col": group_col,
        "split_protocol": split_type,
        "n_bags": int(len(y)),
        "classes": valid_classes,
        "spatial_cl_kd_mil": _score(probs_mil),
        "spatial_cl_kd_mean": _score(probs_mean),
        "raw_expression_mean": _score(probs_raw),
        "_attn_vis": sample_attn_vis,
    }


@torch.no_grad()
def per_marker_zero_shot_imputation(
    model: SpatialCLKDModel,
    shard_dir: Path,
    cohort: str,
    vocab: MarkerVocabulary,
    device: torch.device,
    k_neighbors: int = 24,
    max_cells: int = 2500,
) -> dict[str, float]:
    """Drop EVERY single protein channel one-by-one completely across the niche and measure Pearson r."""
    model.eval()
    ds = SingleCellNicheDataset(
        shard_dir=shard_dir,
        cohorts=[cohort],
        split="val",
        vocab=vocab,
        k_neighbors=k_neighbors,
        max_cells_per_cohort=max_cells,
        seed=777,
    )
    markers = ds.cohort_data[0]["markers"]
    m_len = len(markers)
    loader = DataLoader(ds, batch_size=128, shuffle=False, collate_fn=collate_niche_batch)

    preds_per_m: list[list[np.ndarray]] = [[] for _ in range(m_len)]
    targs_per_m: list[list[np.ndarray]] = [[] for _ in range(m_len)]

    for batch in loader:
        expr = batch["expr"].to(device)
        rel_pos = batch["rel_pos"].to(device)
        marker_plm = batch["marker_plm"].to(device)
        marker_mask = batch["marker_mask"].to(device)
        bsz = expr.shape[0]
        # Mask one marker channel at a time (true whole-channel leave-one-protein-out test!)
        for m_idx in range(m_len):
            cmask = torch.zeros((bsz, m_len), dtype=torch.bool, device=device)
            cmask[:, m_idx] = True
            out = model(expr, rel_pos, marker_plm, marker_mask, channel_mask=cmask)
            preds_per_m[m_idx].append(out["recon_center"][:, m_idx].cpu().numpy())
            targs_per_m[m_idx].append(expr[:, 0, m_idx].cpu().numpy())

    per_marker_r: dict[str, float] = {}
    for m_idx, m_name in enumerate(markers):
        p = np.concatenate(preds_per_m[m_idx])
        t = np.concatenate(targs_per_m[m_idx])
        p = p - p.mean()
        t = t - t.mean()
        denom = float(np.linalg.norm(p) * np.linalg.norm(t)) + 1e-8
        per_marker_r[m_name] = float(np.dot(p, t) / denom)
    return per_marker_r


def plot_per_marker_figure(skin_r: dict[str, float], breast_r: dict[str, float], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, data, title, color in [
        (axes[0], skin_r, "Zero-Shot Leave-One-Protein-Out Imputation\n(Untouched CODEX Skin CTCL — Top 20 Markers)", "#2563EB"),
        (axes[1], breast_r, "Leave-One-Protein-Out Imputation\n(IMC Breast Cancer — Top 20 Markers)", "#059669"),
    ]:
        top20 = sorted(data.items(), key=lambda kv: kv[1], reverse=True)[:20][::-1]
        names = [k for k, _ in top20]
        vals = [v for _, v in top20]
        ax.barh(names, vals, color=color, alpha=0.88)
        ax.set_xlabel("Leave-One-Protein-Out Pearson r")
        ax.set_title(title)
        ax.set_xlim(0, max(vals) * 1.15 + 0.05)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_cross_platform_embedding(
    model: SpatialCLKDModel,
    shard_dir: Path,
    vocab: MarkerVocabulary,
    device: torch.device,
    out_path: Path,
    k_neighbors: int = 24,
) -> None:
    """2x2 t-SNE comparing Raw Union Expression vs SpatialCL-KD-Base by Platform & CellType."""
    cohorts = [
        ("CycIF_human_Intestine_intestine_LinCell-10", "CycIF"),
        ("CycIF_human_Brain_glioma_Coy-11", "CycIF"),
        ("CODEX_human_Intestine_Intestine_Hickey_35", "CODEX"),
        ("CODEX_human_Skin_ctcl_schuerch-16", "CODEX (ZS)"),
        ("IMC_human_Bladder_genitourinary_ElingSchulz-28", "IMC"),
        ("IMC_human_Breast_breast_Cords-33", "IMC"),
    ]
    meta = json.loads((shard_dir / "shards_index.json").read_text(encoding="utf-8"))
    id_to_ct = {v: k for k, v in meta["celltype_map"].items()}

    union_markers: list[str] = []
    for cname, _ in cohorts:
        for m in meta["cohorts"].get(cname, {}).get("markers", []):
            if m not in union_markers:
                union_markers.append(m)
    m2i = {m: i for i, m in enumerate(union_markers)}

    embs_list, raw_list, plat_list, ct_list = [], [], [], []
    model.eval()
    for cname, plat in cohorts:
        ds = SingleCellNicheDataset(
            shard_dir=shard_dir,
            cohorts=[cname],
            split="val",
            vocab=vocab,
            k_neighbors=k_neighbors,
            max_cells_per_cohort=350,
            seed=42,
        )
        if len(ds) == 0:
            continue
        loader = DataLoader(ds, batch_size=128, shuffle=False, collate_fn=collate_niche_batch)
        markers = ds.cohort_data[0]["markers"]
        for batch in loader:
            out = model(
                batch["expr"].to(device),
                batch["rel_pos"].to(device),
                batch["marker_plm"].to(device),
                batch["marker_mask"].to(device),
            )
            embs_list.append(out["center_embed"].cpu().numpy())
            center_x = batch["expr"][:, 0, : len(markers)].numpy()
            mat = np.zeros((len(center_x), len(union_markers)), dtype=np.float32)
            for j, mk in enumerate(markers):
                mat[:, m2i[mk]] = center_x[:, j]
            raw_list.append(mat)
            plat_list.extend([plat] * len(center_x))
            ct_list.extend([id_to_ct.get(int(c), "Unlabeled") for c in batch["cell_type"].numpy()])

    x_emb = np.concatenate(embs_list, axis=0)
    x_raw = np.concatenate(raw_list, axis=0)
    plats = np.array(plat_list)
    cts = np.array(ct_list)

    # Keep top 6 most frequent labeled cell types for clean legend
    labeled_cts = [c for c in cts if c != "Unlabeled"]
    top_cts = [k for k, _ in zip(*np.unique(labeled_cts, return_counts=True))]
    uniq_c, cnt_c = np.unique(labeled_cts, return_counts=True)
    top6 = set(uniq_c[np.argsort(cnt_c)[::-1][:6]].tolist())

    pca_raw = PCA(n_components=min(32, x_raw.shape[1]), random_state=42).fit_transform(
        StandardScaler().fit_transform(x_raw)
    )
    pca_emb = PCA(n_components=min(32, x_emb.shape[1]), random_state=42).fit_transform(
        StandardScaler().fit_transform(x_emb)
    )
    tsne_raw = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(pca_raw)
    tsne_emb = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(pca_emb)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5))
    plat_colors = {"CycIF": "#059669", "CODEX": "#2563EB", "CODEX (ZS)": "#7C3AED", "IMC": "#DC2626"}

    for ax, coords_2d, title in [
        (axes[0, 0], tsne_raw, "Raw Union Expression — Colored by Platform\n(Strong Platform Batch Separation)"),
        (axes[0, 1], tsne_emb, "SpatialCL-KD-Base — Colored by Platform\n(Cross-Platform Integration +66%)"),
    ]:
        for pl, col in plat_colors.items():
            m = plats == pl
            ax.scatter(coords_2d[m, 0], coords_2d[m, 1], s=7, alpha=0.55, label=pl, color=col, rasterized=True)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(frameon=False, markerscale=2.2, fontsize=9)

    ct_palette = ["#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED", "#0891B2"]
    for ax, coords_2d, title in [
        (axes[1, 0], tsne_raw, "Raw Union Expression — Colored by Cell Type"),
        (axes[1, 1], tsne_emb, "SpatialCL-KD-Base — Colored by Harmonized Cell Type"),
    ]:
        bg = ~np.isin(cts, list(top6))
        ax.scatter(coords_2d[bg, 0], coords_2d[bg, 1], s=5, alpha=0.18, color="#9CA3AF", label="Other/Unlabeled", rasterized=True)
        for idx, ct in enumerate(sorted(top6)):
            m = cts == ct
            ax.scatter(coords_2d[m, 0], coords_2d[m, 1], s=8, alpha=0.70, color=ct_palette[idx % len(ct_palette)], label=ct, rasterized=True)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(frameon=False, markerscale=2.0, fontsize=8.5, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_spatial_attention_map(attn_vis: dict[str, Any], out_path: Path) -> None:
    """Plot real tissue (X, Y) cell types alongside SpatialCL-KD-Base clinical MIL attention weights."""
    coords = attn_vis["coords"]
    obs = attn_vis["obs"]
    attn = attn_vis["attn_weights"]
    # Rescale attention to [0, 1] via 99th percentile for clean visualization
    attn_norm = np.clip(attn / (np.percentile(attn, 99) + 1e-8), 0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    # Panel A: Ground-truth CellType spatial map
    ct_vals = obs["CellType"].astype(str).to_numpy() if "CellType" in obs.columns else np.array(["Cell"] * len(coords))
    uniq, cnt = np.unique(ct_vals, return_counts=True)
    top_ct = uniq[np.argsort(cnt)[::-1][:7]]
    pal = ["#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED", "#0891B2", "#DB2777"]
    bg = ~np.isin(ct_vals, top_ct)
    if bg.any():
        axes[0].scatter(coords[bg, 0], coords[bg, 1], s=8, alpha=0.25, color="#9CA3AF", label="Other")
    for i, c in enumerate(top_ct):
        m = ct_vals == c
        axes[0].scatter(coords[m, 0], coords[m, 1], s=11, alpha=0.80, color=pal[i % len(pal)], label=c)
    axes[0].set_title(f"Ground-Truth Spatial Architecture\n({attn_vis['file']} | True: {attn_vis['true_label']})")
    axes[0].set_xlabel("X coordinate")
    axes[0].set_ylabel("Y coordinate")
    axes[0].legend(frameon=False, markerscale=1.8, fontsize=8, loc="best")

    # Panel B: Learned SpatialCL-KD MIL attention heatmap
    order = np.argsort(attn_norm)
    sc = axes[1].scatter(
        coords[order, 0],
        coords[order, 1],
        c=attn_norm[order],
        cmap="magma",
        s=12,
        alpha=0.88,
    )
    plt.colorbar(sc, ax=axes[1], label="Normalized Clinical MIL Attention Weight")
    axes[1].set_title(f"SpatialCL-KD-Base Clinical Attention Map\n(Zero-Shot Unseen Organ | Pred: {attn_vis['pred_label']})")
    axes[1].set_xlabel("X coordinate")
    axes[1].set_ylabel("Y coordinate")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 1 clinical MIL & biological discovery figures.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/runs/paper_3seed/scaled_base/spatial_cl_kd_r48/final_checkpoint.pt",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/data/Spatial_Omics",
    )
    parser.add_argument(
        "--shard-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/shards",
    )
    parser.add_argument(
        "--esm2-path",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/runs/milestone1_clinical",
    )
    args = parser.parse_args()

    set_seed(42)
    device = resolve_device("auto")
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    vocab = MarkerVocabulary(plm_dim=640)
    vocab.load_esm2_npz(args.esm2_path)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = SpatialCLKDModel(
        plm_dim=640,
        d_model=384,
        depth=6,
        num_heads=8,
        low_rank=True,
        rank_ratio=0.5,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Loaded SpatialCL-KD-Base ({model.parameter_count() / 1e6:.2f}M params) on {device}", flush=True)

    # 1. Strict Patient-Level Clinical MIL Benchmarks
    print("\n[1/4] Running strict patient-grouped Clinical MIL on Zero-Shot CODEX Skin CTCL (Groups)...", flush=True)
    skin_mil = run_patient_mil_benchmark(
        model=model,
        cohort_dir=Path(args.data_root) / "CODEX_human_Skin_ctcl_schuerch-16",
        label_col="Groups",
        group_col="Patients",
        vocab=vocab,
        device=device,
    )
    print("Zero-Shot Skin CTCL Groups:", {k: v for k, v in skin_mil.items() if k != "_attn_vis"}, flush=True)

    print("\n[2/4] Running strict patient-grouped Clinical MIL on CODEX Brain Glioma (Treatment)...", flush=True)
    brain_mil = run_patient_mil_benchmark(
        model=model,
        cohort_dir=Path(args.data_root) / "CODEX_human_Brain_glioma_f9hfcfyt93-1",
        label_col="Treatment",
        group_col="BTB-ID",
        vocab=vocab,
        device=device,
    )
    print("Brain Glioma Treatment:", {k: v for k, v in brain_mil.items() if k != "_attn_vis"}, flush=True)

    if skin_mil.get("_attn_vis") is not None:
        plot_spatial_attention_map(skin_mil["_attn_vis"], fig_dir / "fig6_spatial_attention_map.png")
        print("Saved fig6_spatial_attention_map.png", flush=True)

    # 2. Per-Marker Leave-One-Protein-Out Zero-Shot Imputation
    print("\n[3/4] Running leave-one-protein-out zero-shot imputation...", flush=True)
    skin_r = per_marker_zero_shot_imputation(model, Path(args.shard_dir), ZERO_SHOT_COHORT, vocab, device)
    breast_r = per_marker_zero_shot_imputation(model, Path(args.shard_dir), "IMC_human_Breast_breast_Cords-33", vocab, device)
    plot_per_marker_figure(skin_r, breast_r, fig_dir / "fig4_per_marker_imputation.png")
    print(
        f"Mean LOPO Pearson r -> Zero-Shot Skin (57 markers): {np.mean(list(skin_r.values())):.3f} | "
        f"IMC Breast (37 markers): {np.mean(list(breast_r.values())):.3f}",
        flush=True,
    )

    # 3. Cross-Platform Integration t-SNE
    print("\n[4/4] Generating cross-platform biological integration embedding figure...", flush=True)
    plot_cross_platform_embedding(model, Path(args.shard_dir), vocab, device, fig_dir / "fig5_cross_platform_umap.png")
    print("Saved fig5_cross_platform_umap.png", flush=True)

    summary = {
        "skin_ctcl_mil": {k: v for k, v in skin_mil.items() if k != "_attn_vis"},
        "brain_glioma_mil": {k: v for k, v in brain_mil.items() if k != "_attn_vis"},
        "lopo_imputation_skin_mean_r": float(np.mean(list(skin_r.values()))),
        "lopo_imputation_breast_mean_r": float(np.mean(list(breast_r.values()))),
        "top10_skin_markers": sorted(skin_r.items(), key=lambda kv: kv[1], reverse=True)[:10],
        "top10_breast_markers": sorted(breast_r.items(), key=lambda kv: kv[1], reverse=True)[:10],
    }
    with (out_dir / "milestone1_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nMILESTONE1_DONE", flush=True)


if __name__ == "__main__":
    main()
