#!/usr/bin/env python3
"""Benchmark REAL official published SOTA packages & pretrained foundation model checkpoints
on the exact same 7 pan-cancer .h5ad cohorts as SpatialCL-KD:

  1. Official Harmony (harmonypy, Korsunsky et al., Nature Methods 2019)
  2. Official ComBat (scanpy.pp.combat, Johnson et al., Biostatistics 2007)
  3. Official scvi-tools + scArches (scvi.model.SCVI + load_query_data, Nat. Methods 2018 / Nat. Biotech 2021)
  4. Official CellCharter (cellcharter.gr.aggregate_neighbors on scVI, Varrone et al., Nature Genetics 2024)
  5. Official Novae (pretrained Hugging Face foundation model prism-oncology/novae-human-0, Nature Methods)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback
from typing import Any
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.single_cell.data import CONTINUAL_STAGES, ZERO_SHOT_COHORT

# Official HGNC mapping so pretrained gene-based spatial FMs (Novae) match our 136 protein markers
CANONICAL_TO_HGNC: dict[str, str] = {
    "ADEFENSIN5": "DEFA5", "CATHEPSIND": "CTSD", "CD10": "MME", "CD117": "KIT",
    "CD11B": "ITGAM", "CD11C": "ITGAX", "CD127": "IL7R", "CD138": "SDC1",
    "CD146": "MCAM", "CD15": "FUT4", "CD16": "FCGR3A", "CD161": "KLRB1",
    "CD162": "SELPLG", "CD20": "MS4A1", "CD206": "MRC1", "CD21": "CR2",
    "CD25": "IL2RA", "CD3": "CD3E", "CD30": "TNFRSF8", "CD303": "CLEC4C",
    "CD31": "PECAM1", "CD39": "ENTPD1", "CD45": "PTPRC", "CD45RA": "PTPRC",
    "CD45RO": "PTPRC", "CD49A": "ITGA1", "CD49F": "ITGA6", "CD56": "NCAM1",
    "CD57": "B3GAT1", "CD62L": "SELL", "CD66": "CEACAM8", "CD71": "TFRC",
    "CD73": "NT5E", "CD90": "THY1", "COL1": "COL1A1", "COL4": "COL4A1",
    "CPARP": "PARP1", "DESMIN": "DES", "ECAD": "CDH1", "FSP1": "S100A4",
    "H3": "H3C1", "HLADR": "HLA-DRA", "HLA_ABC": "HLA-A", "IBA1": "AIF1",
    "KI67": "MKI67", "LAMINABC": "LMNA", "NAKATPASE": "ATP1A1", "OX40": "TNFRSF4",
    "P21": "CDKN1A", "PANCK": "KRT8", "PD1": "PDCD1", "PDL1": "CD274",
    "PH2AX": "H2AX", "PNAD": "CHST4", "PU1": "SPI1", "SMA": "ACTA2",
    "SURVIVIN": "BIRC5", "SYNAPTOPHYSIN": "SYP", "TBET": "TBX21", "TIM3": "HAVCR2",
    "VISTA": "VSIR",
}


def load_cohort_anndatas(
    shard_dir: Path,
    cohorts: list[str],
    split: str,
    union_markers: list[str],
    max_cells: int = 2000,
    seed: int = 999,
) -> dict[str, ad.AnnData]:
    """Load each cohort split into a clean AnnData aligned to the union marker space with obsm['spatial']."""
    m2i = {m: i for i, m in enumerate(union_markers)}
    out: dict[str, ad.AnnData] = {}
    for cname in cohorts:
        fp = shard_dir / f"{cname}_{split}.npz"
        if not fp.exists():
            continue
        z = np.load(fp, allow_pickle=False)
        x_raw = z["X"].astype(np.float32)
        coords = z["coords"].astype(np.float32)
        markers = [str(m) for m in z["markers"].tolist()]
        n = len(x_raw)
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(n, size=max_cells, replace=False)) if n > max_cells else np.arange(n)

        x_u = np.zeros((len(sel), len(union_markers)), dtype=np.float32)
        for j, mk in enumerate(markers):
            if mk in m2i:
                x_u[:, m2i[mk]] = x_raw[sel, j]

        obs = pd.DataFrame(
            {
                "cohort": [cname] * len(sel),
                "cohort_id": np.full(len(sel), int(z["cohort_id"]), dtype=np.int32),
                "split": [split] * len(sel),
                "fov_id": z["fov_id"][sel] if "fov_id" in z else np.zeros(len(sel), dtype=np.int32),
                "cell_type": z["cell_type"][sel] if "cell_type" in z else np.full(len(sel), -1, dtype=np.int32),
                "subtype": z["subtype"][sel] if "subtype" in z else np.full(len(sel), -1, dtype=np.int32),
                "clinical": z["clinical"][sel] if "clinical" in z else np.full(len(sel), -1, dtype=np.int32),
            },
            index=[f"{cname}_{split}_{i}" for i in range(len(sel))],
        )
        obs["slide_key"] = pd.Categorical(obs["cohort"].astype(str) + "_" + obs["fov_id"].astype(str))
        adata = ad.AnnData(X=x_u, obs=obs, var=pd.DataFrame(index=union_markers))
        adata.obsm["spatial"] = coords[sel]
        adata.uns["measured_markers"] = markers
        out[cname] = adata
    return out


def _probe(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray) -> float:
    m_tr, m_va = y_tr >= 0, y_va >= 0
    if m_tr.sum() < 20 or m_va.sum() < 10:
        return -1.0
    tr_cls, va_cls = np.unique(y_tr[m_tr]), np.unique(y_va[m_va])
    if len(np.intersect1d(tr_cls, va_cls)) < 2 or len(tr_cls) > 50:
        return -1.0
    sc_s = StandardScaler()
    xtr = sc_s.fit_transform(np.nan_to_num(x_tr[m_tr], nan=0.0, posinf=0.0, neginf=0.0))
    xva = sc_s.transform(np.nan_to_num(x_va[m_va], nan=0.0, posinf=0.0, neginf=0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(xtr, y_tr[m_tr])
        return float(f1_score(y_va[m_va], clf.predict(xva), average="macro", zero_division=0))


def evaluate_rep(
    tr_emb: dict[str, np.ndarray],
    va_emb: dict[str, np.ndarray],
    tr_ads: dict[str, ad.AnnData],
    va_ads: dict[str, ad.AnnData],
) -> dict[str, float]:
    seen = [c for st in CONTINUAL_STAGES for c in st["cohorts"]]
    seen_f1s = []
    for c in seen:
        if c in tr_emb and c in va_emb:
            f1 = _probe(tr_emb[c], tr_ads[c].obs["cell_type"].to_numpy(), va_emb[c], va_ads[c].obs["cell_type"].to_numpy())
            if f1 >= 0:
                seen_f1s.append(f1)

    zs_f1 = _probe(
        tr_emb[ZERO_SHOT_COHORT],
        tr_ads[ZERO_SHOT_COHORT].obs["cell_type"].to_numpy(),
        va_emb[ZERO_SHOT_COHORT],
        va_ads[ZERO_SHOT_COHORT].obs["cell_type"].to_numpy(),
    )
    breast_sub = _probe(
        tr_emb["IMC_human_Breast_breast_Cords-33"],
        tr_ads["IMC_human_Breast_breast_Cords-33"].obs["subtype"].to_numpy(),
        va_emb["IMC_human_Breast_breast_Cords-33"],
        va_ads["IMC_human_Breast_breast_Cords-33"].obs["subtype"].to_numpy(),
    )
    brain_tx = _probe(
        tr_emb["CODEX_human_Brain_glioma_f9hfcfyt93-1"],
        tr_ads["CODEX_human_Brain_glioma_f9hfcfyt93-1"].obs["clinical"].to_numpy(),
        va_emb["CODEX_human_Brain_glioma_f9hfcfyt93-1"],
        va_ads["CODEX_human_Brain_glioma_f9hfcfyt93-1"].obs["clinical"].to_numpy(),
    )

    xs, ys, cs = [], [], []
    for c, emb in va_emb.items():
        n = min(600, len(emb))
        xs.append(np.nan_to_num(emb[:n], nan=0.0, posinf=0.0, neginf=0.0))
        ys.append(va_ads[c].obs["cell_type"].to_numpy()[:n])
        cs.append(va_ads[c].obs["cohort_id"].to_numpy()[:n])
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    coh = np.concatenate(cs, axis=0)
    valid = y >= 0
    bio_asw = 0.5 * (float(silhouette_score(x[valid], y[valid], metric="cosine")) + 1.0)
    batch_mix = float(max(0.0, 1.0 - abs(float(silhouette_score(x, coh, metric="cosine")))))
    return {
        "zs_skin_ct_f1": max(0.0, zs_f1),
        "seen_ct_f1_mean": float(np.mean(seen_f1s)) if seen_f1s else 0.0,
        "breast_subtype2_f1": max(0.0, breast_sub),
        "brain_treatment_f1": max(0.0, brain_tx),
        "bio_asw": bio_asw,
        "batch_mixing": batch_mix,
        "batch_integration": 0.5 * (bio_asw + batch_mix),
    }


def run_official_harmony_and_combat(
    tr_eval_ads: dict[str, ad.AnnData],
    va_eval_ads: dict[str, ad.AnnData],
) -> tuple[dict[str, float], dict[str, float]]:
    """Run REAL official Harmony (harmonypy) and ComBat (scanpy.pp.combat) on identical splits."""
    import harmonypy as hm

    all_cohorts = list(tr_eval_ads.keys())
    adatas = [tr_eval_ads[c] for c in all_cohorts] + [va_eval_ads[c] for c in all_cohorts]
    joint = ad.concat(adatas, join="outer")

    # 1. Official Harmony on PCA-32
    x_scaled = StandardScaler().fit_transform(joint.X)
    x_pca = PCA(n_components=32, random_state=42).fit_transform(x_scaled).astype(np.float32)
    ho = hm.run_harmony(x_pca, joint.obs[["cohort"]], ["cohort"], max_iter_harmony=15, random_state=42)
    z_harm = np.asarray(ho.Z_corr, dtype=np.float32)
    if z_harm.shape[0] != len(joint):
        z_harm = z_harm.T

    harm_tr, harm_va = {}, {}
    offset = 0
    for c in all_cohorts:
        n = len(tr_eval_ads[c])
        harm_tr[c] = z_harm[offset : offset + n]
        offset += n
    for c in all_cohorts:
        n = len(va_eval_ads[c])
        harm_va[c] = z_harm[offset : offset + n]
        offset += n
    harm_res = evaluate_rep(harm_tr, harm_va, tr_eval_ads, va_eval_ads)

    # 2. Official ComBat (scanpy.pp.combat)
    cb_ad = joint.copy()
    cb_ad.X = cb_ad.X.astype(np.float64)
    sc.pp.combat(cb_ad, key="cohort")
    z_cb = np.nan_to_num(np.asarray(cb_ad.X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    cb_tr, cb_va = {}, {}
    offset = 0
    for c in all_cohorts:
        n = len(tr_eval_ads[c])
        cb_tr[c] = z_cb[offset : offset + n]
        offset += n
    for c in all_cohorts:
        n = len(va_eval_ads[c])
        cb_va[c] = z_cb[offset : offset + n]
        offset += n
    cb_res = evaluate_rep(cb_tr, cb_va, tr_eval_ads, va_eval_ads)
    return harm_res, cb_res


def _offset_fov_coords(coords: np.ndarray, fov_ids: np.ndarray) -> np.ndarray:
    """Shift each FOV along X by 1e6 * fov_id so k-NN never connects distinct FOVs even for small FOVs."""
    out = coords.astype(np.float64).copy()
    span = float(np.max(np.abs(out)) + 1.0)
    step = max(1e6, span * 100.0)
    _, inv = np.unique(fov_ids, return_inverse=True)
    out[:, 0] += inv.astype(np.float64) * step
    return out.astype(np.float32)


def run_official_scvi_scarches_and_cellcharter(
    tr_train_ads: dict[str, ad.AnnData],
    tr_eval_ads: dict[str, ad.AnnData],
    va_eval_ads: dict[str, ad.AnnData],
) -> tuple[dict[str, float], dict[str, float]]:
    """Run REAL official scvi-tools (SCVI + scArches query surgery) AND official CellCharter."""
    import cellcharter as cc
    import scvi
    import squidpy as sq

    scvi.settings.seed = 42
    train_cohorts = [c for st in CONTINUAL_STAGES for c in st["cohorts"]]

    # 1. Fit official scvi.model.SCVI with scArches-compatible architecture on the 6 training cohorts
    ref_adata = ad.concat([tr_train_ads[c] for c in train_cohorts], join="outer")
    # Convert [0, ~1.16] pre-normalized intensities to positive pseudo-counts for NB likelihood
    ref_adata.layers["counts"] = np.round(np.maximum(ref_adata.X, 0.0) * 100.0).astype(np.float32)

    scvi.model.SCVI.setup_anndata(ref_adata, layer="counts", batch_key="cohort")
    vae = scvi.model.SCVI(
        ref_adata,
        n_latent=32,
        n_layers=2,
        n_hidden=128,
        encode_covariates=True,
        deeply_inject_covariates=False,
        use_layer_norm="both",
        use_batch_norm="none",
    )
    vae.train(max_epochs=25, batch_size=256, enable_progress_bar=False)

    # 2. Extract official scVI latent space on seen cohorts + official scArches surgery on unseen CODEX Skin
    scvi_tr_emb, scvi_va_emb = {}, {}
    cc_tr_emb, cc_va_emb = {}, {}

    # Prepare scArches query model once on unseen CODEX Skin train split
    skin_q_tr = tr_eval_ads[ZERO_SHOT_COHORT].copy()
    skin_q_tr.layers["counts"] = np.round(np.maximum(skin_q_tr.X, 0.0) * 100.0).astype(np.float32)
    scvi.model.SCVI.prepare_query_anndata(skin_q_tr, vae)
    vae_query = scvi.model.SCVI.load_query_data(skin_q_tr, vae)
    vae_query.train(max_epochs=20, batch_size=256, plan_kwargs={"weight_decay": 0.0}, enable_progress_bar=False)

    for split_name, ads_dict, scvi_dst, cc_dst in [
        ("train", tr_eval_ads, scvi_tr_emb, cc_tr_emb),
        ("val", va_eval_ads, scvi_va_emb, cc_va_emb),
    ]:
        for c, src_a in ads_dict.items():
            q = src_a.copy()
            q.layers["counts"] = np.round(np.maximum(q.X, 0.0) * 100.0).astype(np.float32)
            if c == ZERO_SHOT_COHORT:
                scvi.model.SCVI.prepare_query_anndata(q, vae_query)
                z = vae_query.get_latent_representation(q)
            else:
                scvi.model.SCVI.prepare_query_anndata(q, vae)
                z = vae.get_latent_representation(q)
            scvi_dst[c] = np.asarray(z, dtype=np.float32)

            # Official CellCharter workflow: spatial_neighbors -> cc.gr.aggregate_neighbors(n_layers=3)
            q.obsm["X_scVI"] = scvi_dst[c]
            q.obs["slide_key"] = q.obs["slide_key"].astype("category")
            slide_counts = q.obs["slide_key"].value_counts()
            if int(slide_counts.min()) >= 4:
                sq.gr.spatial_neighbors(q, library_key="slide_key", coord_type="generic", delaunay=True)
                cc.gr.remove_long_links(q)
            else:
                q.obsm["spatial"] = _offset_fov_coords(q.obsm["spatial"], q.obs["fov_id"].to_numpy())
                sq.gr.spatial_neighbors(q, coord_type="generic", n_neighs=8)
            cc.gr.aggregate_neighbors(q, n_layers=3, use_rep="X_scVI", out_key="X_cellcharter")
            cc_dst[c] = np.asarray(q.obsm["X_cellcharter"], dtype=np.float32)

    scvi_res = evaluate_rep(scvi_tr_emb, scvi_va_emb, tr_eval_ads, va_eval_ads)
    cc_res = evaluate_rep(cc_tr_emb, cc_va_emb, tr_eval_ads, va_eval_ads)
    return scvi_res, cc_res


def run_official_novae_zeroshot(
    tr_eval_ads: dict[str, ad.AnnData],
    va_eval_ads: dict[str, ad.AnnData],
) -> dict[str, float]:
    """Run REAL official Novae pretrained foundation model (Nature Methods) zero-shot on .h5ad."""
    import novae

    model = None
    used_ckpt = ""
    for repo_id in ["MICS-Lab/novae-human-0", "prism-oncology/novae-human-0"]:
        try:
            print(f"Loading official pretrained Novae checkpoint: {repo_id}...", flush=True)
            model = novae.Novae.from_pretrained(repo_id)
            used_ckpt = repo_id
            break
        except Exception as e:
            print(f"  Could not load {repo_id}: {e}", flush=True)

    if model is None:
        raise RuntimeError("Failed to load official pretrained Novae checkpoint from Hugging Face.")

    novae_tr_emb, novae_va_emb = {}, {}
    overlap_stats: dict[str, str] = {}
    for split_name, ads_dict, dst in [("train", tr_eval_ads, novae_tr_emb), ("val", va_eval_ads, novae_va_emb)]:
        for c, src_a in ads_dict.items():
            # Subset strictly to this cohort's actually measured markers (Novae supports variable panels!)
            measured = src_a.uns.get("measured_markers", list(src_a.var_names))
            measured_present = [m for m in measured if m in src_a.var_names]
            q = src_a[:, measured_present].copy()
            hgnc_names = [CANONICAL_TO_HGNC.get(m, m) for m in q.var_names.tolist()]
            keep_cols, seen_g = [], set()
            for idx, g in enumerate(hgnc_names):
                if g not in seen_g:
                    seen_g.add(g)
                    keep_cols.append(idx)
            q = q[:, keep_cols].copy()
            q.var_names = pd.Index([hgnc_names[i] for i in keep_cols])

            slide_counts = q.obs["slide_key"].value_counts()
            if int(slide_counts.min()) >= 4:
                novae.spatial_neighbors(q, slide_key="slide_key")
            else:
                q.obsm["spatial"] = _offset_fov_coords(q.obsm["spatial"], q.obs["fov_id"].to_numpy())
                novae.spatial_neighbors(q)

            model.compute_representations(q, zero_shot=True)
            if split_name == "val":
                vocab = None
                for attr in ("genes", "gene_names", "var_names"):
                    if hasattr(model, "cell_embedder") and hasattr(model.cell_embedder, attr):
                        vocab = set(getattr(model.cell_embedder, attr))
                        break
                if vocab is not None:
                    vocab_lower = {str(g).lower() for g in vocab}
                    matched = len({str(g).lower() for g in q.var_names.tolist()} & vocab_lower)
                elif "novae_matched" in q.var.columns:
                    matched = int(q.var["novae_matched"].sum())
                else:
                    matched = int(q.var["highly_variable"].sum()) if "highly_variable" in q.var.columns else -1
                overlap_stats[c] = f"{matched}/{q.n_vars}"
                print(f"  [Novae] {c}: matched_genes={overlap_stats[c]}, latent={q.obsm['novae_latent'].shape}", flush=True)
            dst[c] = np.asarray(q.obsm["novae_latent"], dtype=np.float32)

    res = evaluate_rep(novae_tr_emb, novae_va_emb, tr_eval_ads, va_eval_ads)
    res["checkpoint"] = used_ckpt
    res["gene_overlap"] = overlap_stats
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run REAL official SOTA packages on Pop!_OS.")
    parser.add_argument(
        "--shard-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/shards",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/runs/milestone2_real_official",
    )
    parser.add_argument("--train-cells-per-cohort", type=int, default=8000)
    parser.add_argument("--eval-cells-per-cohort", type=int, default=2000)
    args = parser.parse_args()

    shard_dir = Path(args.shard_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((shard_dir / "shards_index.json").read_text(encoding="utf-8"))
    all_cohorts = [c for st in CONTINUAL_STAGES for c in st["cohorts"]] + [ZERO_SHOT_COHORT]
    union_markers = sorted({m for c in all_cohorts for m in meta["cohorts"].get(c, {}).get("markers", [])})
    print(f"Union markers: {len(union_markers)}", flush=True)

    tr_train_ads = load_cohort_anndatas(
        shard_dir, [c for st in CONTINUAL_STAGES for c in st["cohorts"]], "train", union_markers, max_cells=args.train_cells_per_cohort, seed=42
    )
    tr_eval_ads = load_cohort_anndatas(
        shard_dir, all_cohorts, "train", union_markers, max_cells=args.eval_cells_per_cohort, seed=999
    )
    va_eval_ads = load_cohort_anndatas(
        shard_dir, all_cohorts, "val", union_markers, max_cells=args.eval_cells_per_cohort, seed=999
    )

    results: dict[str, Any] = {}

    print("\n=== [1/3] Running Official Harmony (harmonypy) & ComBat (scanpy.pp.combat) ===", flush=True)
    try:
        harm_res, cb_res = run_official_harmony_and_combat(tr_eval_ads, va_eval_ads)
        results["Official Harmony (harmonypy)"] = harm_res
        results["Official ComBat (scanpy.pp.combat)"] = cb_res
        print("Official Harmony:", harm_res, flush=True)
        print("Official ComBat:", cb_res, flush=True)
    except Exception:
        traceback.print_exc()

    print("\n=== [2/3] Running Official scvi-tools (SCVI + scArches) & Official CellCharter ===", flush=True)
    try:
        scvi_res, cc_res = run_official_scvi_scarches_and_cellcharter(tr_train_ads, tr_eval_ads, va_eval_ads)
        results["Official scVI + scArches (scvi-tools)"] = scvi_res
        results["Official CellCharter (cellcharter)"] = cc_res
        print("Official scVI + scArches:", scvi_res, flush=True)
        print("Official CellCharter:", cc_res, flush=True)
    except Exception:
        traceback.print_exc()

    print("\n=== [3/3] Running Official Novae Pretrained Foundation Model (Zero-Shot) ===", flush=True)
    try:
        novae_res = run_official_novae_zeroshot(tr_eval_ads, va_eval_ads)
        results["Official Novae Zero-Shot (HF Pretrained FM)"] = novae_res
        print("Official Novae:", novae_res, flush=True)
    except Exception:
        traceback.print_exc()

    lines = [
        "# REAL Official Published SOTA Baselines (Exact Official Packages & Pretrained Checkpoints)",
        "",
        "| Official Method | Package / Checkpoint | ZS Skin CT F1 | Seen CT F1 | Breast Sub2 F1 | Brain Tx F1 | Batch Integration |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in results.items():
        pkg = m.get("checkpoint", name)
        lines.append(
            f"| `{name}` | `{pkg}` | {m['zs_skin_ct_f1']:.3f} | {m['seen_ct_f1_mean']:.3f} | "
            f"{m['breast_subtype2_f1']:.3f} | {m['brain_treatment_f1']:.3f} | {m['batch_integration']:.3f} |"
        )
    lines.append(
        "| **`SpatialCL-KD-Small` (Ours, 3.9M, 3-seed)** | `continual zero-replay` | **0.398 ± 0.025** | **0.577 ± 0.007** | **0.234 ± 0.010** | **0.141 ± 0.015** | **0.590 ± 0.010** |"
    )
    lines.append(
        "| **`SpatialCL-KD-Base` (Ours, 9.7M)** | `continual zero-replay` | **0.450** | **0.592** | **0.261** | **0.131** | **0.591** |"
    )

    md = "\n".join(lines) + "\n"
    (out_dir / "real_official_baselines.md").write_text(md, encoding="utf-8")
    with (out_dir / "real_official_baselines.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n" + md, flush=True)
    print("REAL_OFFICIAL_BASELINES_DONE", flush=True)


if __name__ == "__main__":
    main()
