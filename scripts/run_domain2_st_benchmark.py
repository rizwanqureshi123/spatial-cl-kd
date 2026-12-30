#!/usr/bin/env python3
"""Domain 2 Benchmark: Panel-Incremental Continual Learning in Targeted Spatial Transcriptomics
(Xenium -> CosMx -> MERSCOPE + Held-Out Unseen Organ Melanoma + Fair Home-Turf Novae Baseline).

Tests whether the exact same VMD + Subspace Preservation double dissociation discovered in spatial
proteomics (CycIF -> CODEX -> IMC) generalizes to a second schema-shifting modality: targeted
single-cell spatial transcriptomics across 3 distinct optical chemistries (10x Xenium, NanoString
CosMx, Vizgen MERSCOPE) with heterogeneous gene panels.

Uses:
  - 5 real human cancer ST slides from `prism-oncology/novae` (strict non-overlapping spatial-block 80/20 splits):
      Stage 1: Xenium Brain GBM (318 genes)
      Stage 2: Xenium Kidney Cancer (377 genes)
      Stage 3: CosMx Liver Cancer (1,197 genes)
      Stage 4: MERSCOPE Ovarian Cancer (500 genes)
      Held-Out Unseen Organ: Xenium Skin Melanoma (382 genes)
  - Frozen 512-d human gene embeddings extracted directly from pretrained `MICS-Lab/novae-human-0`
    (`cell_embedder.embedding`, 60,697 HGNC genes) so SpatialCL-KD and Novae share the exact gene space.
  - Fair home-turf zero-shot evaluation of official pretrained `Novae` (`MICS-Lab/novae-human-0`, 30M cells).
  - Exact same matched-backbone continual suite (3 seeds: 42, 43, 44):
      Naive FT, EWC, LwF, GPM, VMD Only, Orth Only, VMD+Orth, VMD+SVD, 5% Replay, Converged 12-ep Oracle.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any
import warnings

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import scanpy as sc
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, silhouette_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from spatial_kd.distillation.losses import CompressionKDLoss, LowRankSubspaceKDLoss
from spatial_kd.engine.trainer import resolve_device, set_seed
from spatial_kd.single_cell.continual import (
    EWCRegularizer,
    GradientProjectionMemory,
    HistoricalSubspaceBank,
    _knn_lisi_score,
    _pearson_r,
    sample_whole_channel_mask,
)
from spatial_kd.single_cell.model import SpatialCLKDModel

ST_SLIDES = [
    ("stage1_xenium_gbm",     "Xenium_V1_FFPE_Human_Brain_Glioblastoma_With_Addon_outs", 0),
    ("stage2_xenium_kidney",  "Xenium_V1_hKidney_cancer_section_outs",                   1),
    ("stage3_cosmx_liver",    "cosmx_cancer_liver",                                      2),
    ("stage4_merscope_ov",    "HumanOvarianCancerPatient2Slice2_region_0",               3),
    ("heldout_xenium_skin",   "Xeniumranger_V1_hSkin_Melanoma_Add_on_FFPE_outs",         4),
]

ST_STAGES = [
    {"stage_id": 1, "name": "stage1_xenium_gbm",    "cohorts": ["stage1_xenium_gbm"]},
    {"stage_id": 2, "name": "stage2_xenium_kidney", "cohorts": ["stage2_xenium_kidney"]},
    {"stage_id": 3, "name": "stage3_cosmx_liver",   "cohorts": ["stage3_cosmx_liver"]},
    {"stage_id": 4, "name": "stage4_merscope_ov",   "cohorts": ["stage4_merscope_ov"]},
]
ST_HELDOUT = "heldout_xenium_skin"


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _agg(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    if not vals:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def prepare_st_shards(cache_dir: Path, max_genes_per_slide: int = 80, max_cells_per_slide: int = 24000, k_neighbors: int = 16) -> dict[str, Any]:
    """Download 5 real human ST slides, extract Novae 512-d gene embeddings, spatial splits, and Novae zero-shot baseline."""
    import novae

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "st_shards_meta.json"
    gene_emb_path = cache_dir / "novae_gene_embeddings_512d.npz"
    if meta_path.exists() and gene_emb_path.exists():
        print(f"[CACHE] Reusing prepared Domain 2 ST shards in {cache_dir}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    print("[1/3] Loading pretrained MICS-Lab/novae-human-0 (for 512-d gene embeddings & fair home-turf baseline)...", flush=True)
    novae_model = novae.Novae.from_pretrained("MICS-Lab/novae-human-0")
    ce = novae_model.cell_embedder
    novae_genes = list(ce.gene_names)
    novae_g2i = {g.upper(): i for i, g in enumerate(novae_genes)}
    novae_W = ce.embedding.weight.detach().float().cpu().numpy()  # [60697, 512]
    novae_W = novae_W / (np.linalg.norm(novae_W, axis=1, keepdims=True) + 1e-8)

    gene_embs_used: dict[str, np.ndarray] = {}
    slides_meta: dict[str, Any] = {}
    novae_eval_results: dict[str, Any] = {}

    for slide_key, pattern, coh_id in ST_SLIDES:
        print(f"\n[2/3] Downloading & preparing {slide_key} ({pattern})...", flush=True)
        ad_list = novae.data.load_dataset(pattern=pattern, annotations=True)
        adata = ad_list[0]
        coords_full = np.asarray(adata.obsm["spatial"], dtype=np.float32)

        # Deterministically crop a contiguous spatial region if slide is huge (> max_cells_per_slide)
        # so local tissue geometry stays 100% intact!
        if adata.n_obs > max_cells_per_slide:
            center = np.median(coords_full, axis=0)
            dists = np.sum((coords_full - center) ** 2, axis=1)
            keep_c = np.argsort(dists)[:max_cells_per_slide]
            keep_c.sort()
            adata = adata[keep_c].copy()
            coords_full = coords_full[keep_c]

        # Keep genes present in Novae's 60,697 human gene vocabulary
        var_upper = [str(g).upper() for g in adata.var_names.tolist()]
        in_novae = [i for i, g in enumerate(var_upper) if g in novae_g2i]
        adata = adata[:, in_novae].copy()

        # Log1p normalize counts for gene selection & clustering
        X_dense = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        X_dense = np.nan_to_num(X_dense.astype(np.float32), nan=0.0)
        if X_dense.max() > 30.0:
            X_log = np.log1p(np.clip(X_dense, 0.0, None))
        else:
            X_log = X_dense

        # Select top `max_genes_per_slide` highest-variance expressed genes on this platform
        # (preserves realistic cross-platform gene overlap while keeping panel size fast for multi-seed runs)
        stds = X_log.std(axis=0)
        means = X_log.mean(axis=0)
        score = stds * np.sqrt(np.clip(means, 1e-4, None))
        top_g = np.argsort(score)[::-1][: min(max_genes_per_slide, X_log.shape[1])]
        top_g.sort()

        sel_genes = [str(adata.var_names[i]).upper() for i in top_g]
        for g in sel_genes:
            gene_embs_used[g] = novae_W[novae_g2i[g]].astype(np.float32)

        # Build clean cell-state ground truth (10 transcriptional clusters on full log-normalized panel via PCA+KMeans)
        # Note: clustered on FULL measured gene panel of this slide (318..1,197 genes) BEFORE selecting top 80 genes!
        X_full_std = StandardScaler().fit_transform(X_log)
        # Fast randomized SVD for 20-d PCA
        u, s, _ = np.linalg.svd(X_full_std - X_full_std.mean(axis=0, keepdims=True), full_matrices=False)
        pcs = (u[:, : min(20, u.shape[1])] * s[: min(20, len(s))]).astype(np.float32)
        km = MiniBatchKMeans(n_clusters=10, batch_size=2048, random_state=42, n_init=5)
        cell_types = km.fit_predict(pcs).astype(np.int32)

        # Strict non-overlapping spatial-block 80%/20% train/val split (split along X coordinate 80th percentile!)
        x_cut = float(np.percentile(coords_full[:, 0], 80.0))
        val_mask = coords_full[:, 0] >= x_cut
        tr_mask = ~val_mask

        # Normalize selected top-80 genes using TRAIN statistics only (zero leakage!)
        X_sub = X_log[:, top_g]
        mu = X_sub[tr_mask].mean(axis=0, keepdims=True)
        sd = X_sub[tr_mask].std(axis=0, keepdims=True) + 1e-6
        X_norm = np.clip((X_sub - mu) / sd, -5.0, 5.0).astype(np.float16)

        # Save train and val shards with exact intra-split k-NN graphs
        for split_name, smask in [("train", tr_mask), ("val", val_mask)]:
            xs = X_norm[smask]
            cs = coords_full[smask]
            ys = cell_types[smask]
            tree = cKDTree(cs)
            _, knn = tree.query(cs, k=min(k_neighbors, len(cs)))
            if knn.shape[1] < k_neighbors:
                knn = np.concatenate([knn, np.repeat(knn[:, -1:], k_neighbors - knn.shape[1], axis=1)], axis=1)
            np.savez(
                cache_dir / f"{slide_key}_{split_name}.npz",
                X=xs,
                coords=cs,
                knn_idx=knn.astype(np.int32),
                markers=np.asarray(sel_genes),
                cell_type=ys,
                cohort_id=np.int32(coh_id),
            )

        # Evaluate Official Pretrained Novae (Home Turf!) on this exact slide & spatial split
        print(f"      Evaluating official pretrained Novae (30M-cell ST FM) on {slide_key}...", flush=True)
        try:
            # Subsample cleanly to <= 8000 train + 2000 val cells for fast, deadlock-free Novae inference
            tr_idx_all = np.where(tr_mask)[0]
            va_idx_all = np.where(val_mask)[0]
            rng_n = np.random.default_rng(42)
            tr_sub = np.sort(rng_n.choice(tr_idx_all, size=min(6000, len(tr_idx_all)), replace=False))
            va_sub = np.sort(rng_n.choice(va_idx_all, size=min(2000, len(va_idx_all)), replace=False))
            comb_idx = np.concatenate([tr_sub, va_sub])
            ad_nov = adata[comb_idx].copy()
            novae.utils.spatial_neighbors(ad_nov)
            accel = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                novae_model.compute_representations(ad_nov, zero_shot=True, accelerator=accel, num_workers=0)
            except TypeError:
                novae_model.compute_representations(ad_nov, zero_shot=True, num_workers=0)
            z_nov = np.asarray(ad_nov.obsm["novae_latent"], dtype=np.float32)
            n_tr_s = len(tr_sub)
            sc_n = StandardScaler()
            xtr_n = sc_n.fit_transform(z_nov[:n_tr_s])
            xva_n = sc_n.transform(z_nov[n_tr_s:])
            clf_n = LogisticRegression(max_iter=1000, C=1.0)
            clf_n.fit(xtr_n, cell_types[tr_sub])
            pred_n = clf_n.predict(xva_n)
            nov_f1 = float(f1_score(cell_types[va_sub], pred_n, average="macro", zero_division=0))
            novae_eval_results[slide_key] = {
                "novae_ct_f1": round(nov_f1, 4),
                "novae_val_embed_path": str(cache_dir / f"{slide_key}_novae_val_emb.npz"),
            }
            np.savez(
                cache_dir / f"{slide_key}_novae_val_emb.npz",
                emb=z_nov[n_tr_s : n_tr_s + 600],
                y=cell_types[va_sub[:600]].astype(np.int32),
            )
            print(f"      [Novae Home-Turf] {slide_key}: Linear-Probe F1 = {nov_f1:.4f}", flush=True)
        except Exception as exc:
            print(f"      [warn] Novae eval failed on {slide_key}: {exc}", flush=True)
            novae_eval_results[slide_key] = {"error": str(exc)}

        slides_meta[slide_key] = {
            "pattern": pattern,
            "n_cells_used": int(adata.n_obs),
            "n_train": int(tr_mask.sum()),
            "n_val": int(val_mask.sum()),
            "n_raw_genes": int(adata.n_vars),
            "n_selected_genes": len(sel_genes),
            "genes": sel_genes,
        }

    # Compute pairwise gene overlaps across platforms
    overlaps = {}
    keys = [s[0] for s in ST_SLIDES]
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            g1, g2 = set(slides_meta[keys[i]]["genes"]), set(slides_meta[keys[j]]["genes"])
            overlaps[f"{keys[i]}__vs__{keys[j]}"] = {
                "shared": len(g1 & g2),
                "jaccard": round(len(g1 & g2) / float(max(1, len(g1 | g2))), 3),
            }

    np.savez_compressed(gene_emb_path, **gene_embs_used)
    # Compute Novae multi-platform scIB integration score across the 5 ST slides
    nov_xs, nov_ys, nov_cs = [], [], []
    for slide_key, _, coh_id in ST_SLIDES:
        p = cache_dir / f"{slide_key}_novae_val_emb.npz"
        if p.exists():
            d_emb = np.load(p, allow_pickle=False)
            e = d_emb["emb"]
            y = d_emb["y"].astype(np.int32) + coh_id * 10
            nov_xs.append(e)
            nov_ys.append(y)
            nov_cs.append(np.full(len(e), coh_id, dtype=np.int32))
    nov_scib = {}
    if len(nov_xs) >= 2:
        nx = np.concatenate(nov_xs, axis=0)
        ny = np.concatenate(nov_ys, axis=0)
        nc = np.concatenate(nov_cs, axis=0)
        bio_asw = 0.5 * (float(silhouette_score(nx, ny, metric="cosine")) + 1.0)
        c_lisi = 1.0 - _knn_lisi_score(nx, ny, k=30)
        b_mix = float(max(0.0, 1.0 - abs(float(silhouette_score(nx, nc, metric="cosine")))))
        i_lisi = _knn_lisi_score(nx, nc, k=30)
        nov_scib = {
            "bio_asw": round(bio_asw, 4),
            "batch_asw": round(b_mix, 4),
            "scib_clisi": round(c_lisi, 4),
            "scib_ilisi": round(i_lisi, 4),
            "scib_overall": round(0.6 * 0.5 * (bio_asw + c_lisi) + 0.4 * 0.5 * (b_mix + i_lisi), 4),
        }

    meta = {
        "n_unique_genes": len(gene_embs_used),
        "gene_emb_dim": 512,
        "slides": slides_meta,
        "gene_overlaps": overlaps,
        "novae_home_turf": novae_eval_results,
        "novae_scib": nov_scib,
    }
    _save_json(meta_path, meta)
    print(f"\n[3/3] Saved Domain 2 ST shards ({len(gene_embs_used)} unique genes) & Novae home-turf baseline!", flush=True)
    return meta


class STNicheDataset(Dataset):
    def __init__(
        self,
        cache_dir: Path,
        cohorts: list[str],
        split: str,
        gene_embs: dict[str, np.ndarray],
        k_neighbors: int = 16,
        max_cells: int = 12000,
        seed: int = 42,
    ) -> None:
        self.k_neighbors = k_neighbors
        self.cohort_data = []
        self.sample_map = []
        rng = np.random.default_rng(seed)

        for cname in cohorts:
            z = np.load(cache_dir / f"{cname}_{split}.npz", allow_pickle=False)
            X = z["X"]
            coords = z["coords"]
            knn = z["knn_idx"]
            genes = [str(g) for g in z["markers"].tolist()]
            g_emb = np.stack([gene_embs[g] for g in genes], axis=0).astype(np.float32)
            ct = z["cell_type"]
            cid = int(z["cohort_id"])
            slot = len(self.cohort_data)
            self.cohort_data.append(
                {"name": cname, "X": X, "coords": coords, "knn": knn, "genes": genes, "gene_emb": g_emb, "ct": ct, "cid": cid}
            )
            idx = rng.choice(len(X), size=min(max_cells, len(X)), replace=False) if len(X) > max_cells else np.arange(len(X))
            idx.sort()
            for i in idx:
                self.sample_map.append((slot, int(i)))

    def __len__(self) -> int:
        return len(self.sample_map)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        slot, ci = self.sample_map[idx]
        cd = self.cohort_data[slot]
        nbrs = cd["knn"][ci][: self.k_neighbors]
        expr = cd["X"][nbrs].astype(np.float32)
        pos = cd["coords"][nbrs].astype(np.float32)
        rel = pos - pos[0:1, :]
        rms = float(np.sqrt(np.mean(np.sum(rel ** 2, axis=-1)))) + 1e-4
        rel = np.clip(rel / rms, -5.0, 5.0).astype(np.float32)
        return {
            "expr": torch.from_numpy(expr),
            "rel_pos": torch.from_numpy(rel),
            "marker_plm": torch.from_numpy(cd["gene_emb"]),
            "cell_type": int(cd["ct"][ci]),
            "cohort_id": int(cd["cid"]),
        }


def collate_st(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    k = batch[0]["expr"].shape[0]
    m_max = max(b["expr"].shape[1] for b in batch)
    dim = batch[0]["marker_plm"].shape[1]
    expr = torch.zeros((bsz, k, m_max), dtype=torch.float32)
    rel = torch.zeros((bsz, k, 2), dtype=torch.float32)
    plm = torch.zeros((bsz, m_max, dim), dtype=torch.float32)
    mask = torch.zeros((bsz, m_max), dtype=torch.bool)
    ct = torch.zeros((bsz,), dtype=torch.long)
    cid = torch.zeros((bsz,), dtype=torch.long)
    for i, b in enumerate(batch):
        m = b["expr"].shape[1]
        expr[i, :, :m] = b["expr"]
        rel[i] = b["rel_pos"]
        plm[i, :m] = b["marker_plm"]
        mask[i, :m] = True
        ct[i] = b["cell_type"]
        cid[i] = b["cohort_id"]
    return {
        "expr": expr,
        "rel_pos": rel,
        "marker_plm": plm,
        "marker_mask": mask,
        "marker_ids": torch.zeros((bsz, m_max), dtype=torch.long),
        "cell_type": ct,
        "cohort_id": cid,
    }


@torch.no_grad()
def eval_st_slide(model, cache_dir: Path, cname: str, gene_embs: dict[str, np.ndarray], device: torch.device) -> dict[str, Any]:
    model.eval()
    def _ext(split: str):
        ds = STNicheDataset(cache_dir, [cname], split, gene_embs, k_neighbors=16, max_cells=2000, seed=999)
        dl = DataLoader(ds, batch_size=96, shuffle=False, collate_fn=collate_st)
        gen = torch.Generator(device="cpu").manual_seed(777)
        embs, cts, cids, rs = [], [], [], []
        for b in dl:
            ex, rp, plm, mk = b["expr"].to(device), b["rel_pos"].to(device), b["marker_plm"].to(device), b["marker_mask"].to(device)
            out = model(ex, rp, plm, mk)
            embs.append(out["center_embed"].cpu().numpy())
            cts.append(b["cell_type"].numpy())
            cids.append(b["cohort_id"].numpy())
            cm = sample_whole_channel_mask(mk, mask_ratio=0.25, generator=gen)
            om = model(ex, rp, plm, mk, channel_mask=cm)
            act = cm & mk
            if act.sum() > 0:
                rs.append(_pearson_r(om["recon_center"][act], ex[:, 0, :][act]))
        return np.concatenate(embs), np.concatenate(cts), np.concatenate(cids), float(np.mean(rs)) if rs else 0.0

    etr, ytr, _, _ = _ext("train")
    eva, yva, cva, imp_r = _ext("val")
    sc = StandardScaler()
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.fit_transform(etr), ytr)
    f1 = float(f1_score(yva, clf.predict(sc.transform(eva)), average="macro", zero_division=0))
    return {"ct_f1": f1, "imp_r": imp_r, "_emb": eva[:600], "_y": yva[:600], "_c": cva[:600]}


def run_st_method(
    name: str,
    cfg: dict[str, Any],
    cache_dir: Path,
    gene_embs: dict[str, np.ndarray],
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    device = resolve_device("auto")
    t0 = time.perf_counter()

    model = SpatialCLKDModel(
        plm_dim=512,
        d_model=192,
        depth=4,
        num_heads=6,
        low_rank=True,
        rank_ratio=0.5,
    ).to(device)

    use_vmd = bool(cfg.get("use_vmd", False))
    use_overlap_gated_vmd = bool(cfg.get("use_overlap_gated_vmd", False))
    gate_tau_low = float(cfg.get("gate_tau_low", 0.15))
    gate_tau_high = float(cfg.get("gate_tau_high", 0.35))
    use_svd = bool(cfg.get("use_svd", False))
    use_full = bool(cfg.get("use_full", False))
    use_orth = bool(cfg.get("use_orth", False))
    use_ewc = bool(cfg.get("use_ewc", False))
    use_gpm = bool(cfg.get("use_gpm", False))
    replay_ratio = float(cfg.get("replay_ratio", 0.0))
    is_oracle = bool(cfg.get("is_oracle", False))
    epochs = int(cfg.get("epochs", 4))
    stage_gate_history: list[dict[str, Any]] = []

    comp_kd = CompressionKDLoss(cosine_weight=1.0, smooth_l1_weight=0.5)
    lr_kd = LowRankSubspaceKDLoss(rank=32, svd_weight=1.0, gram_weight=0.5)
    subspace_bank = HistoricalSubspaceBank(max_rank=32)
    ewc = EWCRegularizer()
    gpm = GradientProjectionMemory(threshold=0.92, max_rank=32)

    hist_gene_bank: dict[str, np.ndarray] = {}
    replay_subsets: list[Subset] = []
    prev_teacher = None

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    if is_oracle:
        schedule = [{"stage_id": 1, "name": "joint_all_4_st", "cohorts": [st["cohorts"][0] for st in ST_STAGES]}]
    else:
        schedule = ST_STAGES

    first_imp: dict[str, float] = {}
    seen: list[str] = []

    for st in schedule:
        ds_tr = STNicheDataset(cache_dir, st["cohorts"], "train", gene_embs, k_neighbors=16, max_cells=10000, seed=seed + st["stage_id"] * 17)
        eff_ds = ConcatDataset([ds_tr, *replay_subsets]) if replay_subsets else ds_tr
        dl = DataLoader(eff_ds, batch_size=64, shuffle=True, collate_fn=collate_st, drop_last=True)
        stage_dl = DataLoader(ds_tr, batch_size=64, shuffle=True, collate_fn=collate_st, drop_last=False)

        hist_plm = torch.from_numpy(np.stack(list(hist_gene_bank.values()), axis=0).astype(np.float32)).to(device) if hist_gene_bank else None

        stage_vmd_weight = 0.50 if use_vmd else 0.0
        stage_gpm_active = use_gpm
        if use_overlap_gated_vmd and hist_gene_bank:
            curr_genes = {g for cd in ds_tr.cohort_data for g in cd["genes"]}
            hist_genes = set(hist_gene_bank.keys())
            rho_t = len(curr_genes & hist_genes) / float(max(1, len(curr_genes)))
            g_t = float(np.clip((rho_t - gate_tau_low) / max(1e-6, gate_tau_high - gate_tau_low), 0.0, 1.0))
            stage_vmd_weight = 0.50 * g_t
            stage_gpm_active = bool(use_gpm or (g_t < 0.5))
            stage_gate_history.append({
                "stage_id": int(st["stage_id"]),
                "stage_name": str(st["name"]),
                "n_curr_genes": len(curr_genes),
                "n_shared_with_hist": len(curr_genes & hist_genes),
                "rho_t": round(rho_t, 4),
                "vmd_gate": round(g_t, 4),
                "gpm_active": stage_gpm_active,
            })

        lr = 4e-4 if st["stage_id"] == 1 else 2.8e-4
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl)), eta_min=1e-5)

        for _ in range(epochs):
            model.train()
            for b in dl:
                ex, rp, plm, mk = b["expr"].to(device), b["rel_pos"].to(device), b["marker_plm"].to(device), b["marker_mask"].to(device)
                cm = sample_whole_channel_mask(mk, mask_ratio=0.25)

                prev_out = None
                if prev_teacher is not None:
                    with torch.no_grad():
                        prev_out = prev_teacher(ex, rp, plm, mk)

                with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                    out = model(ex, rp, plm, mk, channel_mask=cm)
                    act = cm & mk
                    loss = F.mse_loss(out["recon_center"][act], ex[:, 0, :][act]) if act.sum() > 0 else out["recon_center"].sum() * 0.0

                    if use_ewc:
                        loss = loss + 40.0 * ewc.penalty(model)

                    if prev_out is not None:
                        if use_full:
                            loss = loss + 0.50 * (comp_kd(out["center_embed"], prev_out["center_embed"]) + 0.5 * comp_kd(out["niche_embed"], prev_out["niche_embed"]))
                        if use_svd:
                            lc, _ = lr_kd(out["center_embed"], prev_out["center_embed"])
                            ln, _ = lr_kd(out["niche_embed"], prev_out["niche_embed"])
                            loss = loss + 0.45 * (lc + 0.5 * ln)
                        if use_orth:
                            loss = loss + 0.35 * subspace_bank.orthogonal_preservation_loss(out["center_embed"], prev_out["center_embed"])
                        if stage_vmd_weight > 1e-6 and hist_plm is not None:
                            nq = min(32, hist_plm.shape[0])
                            q_idx = torch.randperm(hist_plm.shape[0], device=device)[:nq]
                            qp = hist_plm[q_idx]
                            with torch.no_grad():
                                tv = prev_teacher.decode_query_markers(prev_out["center_embed"], prev_out["niche_embed"], qp)
                            sv = model.decode_query_markers(out["center_embed"], out["niche_embed"], qp)
                            loss = loss + stage_vmd_weight * F.smooth_l1_loss(sv, tv)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                if stage_gpm_active:
                    gpm.project_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

        for cd in ds_tr.cohort_data:
            for g, v in zip(cd["genes"], cd["gene_emb"]):
                hist_gene_bank[g] = v

        if replay_ratio > 0:
            n_k = max(32, int(round(len(ds_tr) * replay_ratio)))
            ri = np.random.default_rng(seed + st["stage_id"] * 97).choice(len(ds_tr), size=min(n_k, len(ds_tr)), replace=False).tolist()
            replay_subsets.append(Subset(ds_tr, ri))
        if use_ewc:
            ewc.consolidate(model, stage_dl, device)
        if use_gpm or use_overlap_gated_vmd:
            model.eval()
            gpm.update(model, stage_dl, device)
        if use_orth:
            model.eval()
            coll = []
            with torch.no_grad():
                for bi, b in enumerate(stage_dl):
                    if bi >= 16:
                        break
                    coll.append(model(b["expr"].to(device), b["rel_pos"].to(device), b["marker_plm"].to(device), b["marker_mask"].to(device))["center_embed"].cpu())
            if coll:
                subspace_bank.update(torch.cat(coll, dim=0))
        if use_vmd or use_overlap_gated_vmd or use_svd or use_full or use_orth:
            prev_teacher = copy.deepcopy(model).eval()
            for p in prev_teacher.parameters():
                p.requires_grad_(False)

        for c in st["cohorts"]:
            if c not in seen:
                seen.append(c)
                if not is_oracle:
                    r_init = eval_st_slide(model, cache_dir, c, gene_embs, device)
                    first_imp[c] = r_init["imp_r"]

    # Final evaluation across all 4 seen slides + permanently held-out skin melanoma slide
    fin = {}
    for c in seen + [ST_HELDOUT]:
        fin[c] = eval_st_slide(model, cache_dir, c, gene_embs, device)

    last_c = set(ST_STAGES[-1]["cohorts"]) if not is_oracle else set()
    bwt_vals = [fin[c]["imp_r"] - first_imp[c] for c in first_imp if c not in last_c]
    bwt_imp = float(np.mean(bwt_vals)) if bwt_vals else 0.0

    # scIB integration across all 5 ST slides (slide-specific transcriptional state IDs = y + cohort_id * 10)
    xs = np.concatenate([fin[c]["_emb"] for c in fin], axis=0)
    ys = np.concatenate([fin[c]["_y"] + fin[c]["_c"] * 10 for c in fin], axis=0)
    cs = np.concatenate([fin[c]["_c"] for c in fin], axis=0)
    bio_asw = 0.5 * (float(silhouette_score(xs, ys, metric="cosine")) + 1.0)
    clisi = 1.0 - _knn_lisi_score(xs, ys, k=30)
    b_mix = float(max(0.0, 1.0 - abs(float(silhouette_score(xs, cs, metric="cosine")))))
    ilisi = _knn_lisi_score(xs, cs, k=30)
    scib = 0.6 * 0.5 * (bio_asw + clisi) + 0.4 * 0.5 * (b_mix + ilisi)

    ho_f1 = fin[ST_HELDOUT]["ct_f1"]
    ho_imp = fin[ST_HELDOUT]["imp_r"]
    seen_f1 = float(np.mean([fin[c]["ct_f1"] for c in seen]))
    seen_imp = float(np.mean([fin[c]["imp_r"] for c in seen]))
    anti_f = max(0.0, 1.0 + 2.0 * min(0.0, bwt_imp))
    comp = 0.25 * ho_f1 + 0.20 * max(0.0, ho_imp) + 0.20 * seen_f1 + 0.15 * max(0.0, seen_imp) + 0.10 * scib + 0.10 * anti_f

    return {
        "method": name,
        "params_m": round(model.parameter_count() / 1e6, 2),
        "heldout_melanoma_f1": round(ho_f1, 4),
        "heldout_melanoma_imp_r": round(ho_imp, 4),
        "seen_f1_mean": round(seen_f1, 4),
        "seen_imp_mean": round(seen_imp, 4),
        "bwt_imp_r": round(bwt_imp, 4),
        "scib_overall": round(scib, 4),
        "composite_score": round(comp, 4),
        "per_slide": {c: {"ct_f1": round(v["ct_f1"], 4), "imp_r": round(v["imp_r"], 4)} for c, v in fin.items()},
        "stage_gate_history": stage_gate_history,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Domain 2 Targeted Spatial Transcriptomics Continual Benchmark")
    parser.add_argument("--cache-dir", type=str, default="/home/rizwanqureshi12/foundation_model/data/domain2_st_shards")
    parser.add_argument("--out-json", type=str, default="/home/rizwanqureshi12/foundation_model/runs/domain2_st/domain2_st_summary.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--only-configs", type=str, nargs="*", default=[])
    parser.add_argument("--prep-only", action="store_true", help="Only download/prepare shards & run Novae home-turf baseline (CPU-friendly).")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_json = Path(args.out_json)
    meta = prepare_st_shards(cache_dir)

    if args.prep_only:
        print("Prep + Novae home-turf baseline complete!", flush=True)
        return

    ge_npz = np.load(cache_dir / "novae_gene_embeddings_512d.npz", allow_pickle=False)
    gene_embs = {k: ge_npz[k] for k in ge_npz.files}

    results: dict[str, Any] = json.loads(out_json.read_text()) if out_json.exists() else {}
    results.setdefault("meta", meta)
    results.setdefault("methods", {})

    specs = [
        ("naive_ft_lr",               {}),
        ("ewc_lr",                    {"use_ewc": True}),
        ("lwf_full_kd_lr",            {"use_full": True}),
        ("gpm_lr",                    {"use_gpm": True}),
        ("vmd_only_lr",               {"use_vmd": True}),
        ("orth_only_lr",              {"use_orth": True}),
        ("svd_only_lr",               {"use_svd": True}),
        ("vmd_plus_orth_lr",          {"use_vmd": True, "use_orth": True}),
        ("vmd_plus_svd_lr",           {"use_vmd": True, "use_svd": True}),
        ("gpm_plus_orth_lr",          {"use_gpm": True, "use_orth": True}),
        ("adaptive_vmd_subspace_lr",  {"use_overlap_gated_vmd": True, "use_orth": True}),
        ("er_replay_5pct_lr",         {"replay_ratio": 0.05}),
        ("joint_oracle_12ep_lr",      {"is_oracle": True, "epochs": 12}),
    ]
    only_set = set(args.only_configs)

    for mname, cfg in specs:
        if only_set and mname not in only_set:
            continue
        results["methods"].setdefault(mname, {"per_seed": {}})
        for s in args.seeds:
            sk = str(s)
            if sk in results["methods"][mname]["per_seed"]:
                print(f"[SKIP] ST/{mname} seed={s}", flush=True)
                continue
            print(f"[RUN] ST/{mname} seed={s} ...", flush=True)
            res = run_st_method(mname, cfg, cache_dir, gene_embs, seed=s)
            results["methods"][mname]["per_seed"][sk] = res
            rows = list(results["methods"][mname]["per_seed"].values())
            results["methods"][mname]["aggregate"] = {
                k: _agg(rows, k)
                for k in ("heldout_melanoma_f1", "heldout_melanoma_imp_r", "seen_f1_mean", "seen_imp_mean", "bwt_imp_r", "scib_overall", "composite_score")
            }
            _save_json(out_json, results)
            print(
                f"[DONE] ST/{mname:20s} seed={s} ({res['elapsed_sec']:.0f}s) | "
                f"HO_F1={res['heldout_melanoma_f1']:.3f} HO_Imp={res['heldout_melanoma_imp_r']:.3f} "
                f"SeenF1={res['seen_f1_mean']:.3f} BWT={res['bwt_imp_r']:+.3f} scIB={res['scib_overall']:.3f} Comp={res['composite_score']:.4f}",
                flush=True,
            )

    print("\n================ DOMAIN 2 ST BENCHMARK COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
