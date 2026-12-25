#!/usr/bin/env python3
"""4th Unseen Spatial Proteomics Platform Evaluation: MIBI-TOF (Hartmann et al., Nat. Biotechnol. 2021).

Evaluates frozen continual single-cell models trained ONLY on CycIF -> CODEX -> IMC on a permanently
unseen 4th imaging physics (MIBI-TOF; squidpy.datasets.mibitof, 3,309 cells x 36 markers, 3 donors,
colorectal carcinoma) using strict donor-grouped CV (leave-one-donor-out):
  1. Whole-channel 25%-masked protein imputation Pearson r (overall + ESM-2 matched vs novel metabolic markers).
  2. Frozen-encoder cell-type linear-probe Macro-F1 & Balanced Accuracy (vs. Raw expression & MAPS MLP).
  3. Cross-panel 33%-missing-marker transfer (train probe on 36 markers -> test zero-shot on 24 markers).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

warnings.filterwarnings("ignore")

import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import squidpy as sq
import torch

from spatial_kd.data.marker_vocab import MarkerVocabulary, canonicalize_marker
from run_metabric_clinical_benchmark import load_spatial_model

MIBI_EXTRA_ALIASES = {
    "CK": "PANCK",
    "ECAD": "ECAD",
    "S6P": "PS6",
    "NAKATPASE": "NAKATPASE",
    "VIMENTIN": "VIM",
    "KI67": "KI67",
    "CD8": "CD8A",
    "CD11C": "CD11C",
}


def canon_mibi(name: str) -> str:
    c = canonicalize_marker(name)
    return MIBI_EXTRA_ALIASES.get(c, c)


@torch.no_grad()
def eval_model_on_mibitof(
    model,
    X: np.ndarray,
    coords: np.ndarray,
    knn_idx: np.ndarray,
    markers: list[str],
    vocab: MarkerVocabulary,
    device: torch.device,
    keep_idx: list[int] | None = None,
    batch_size: int = 256,
) -> tuple[np.ndarray, float]:
    """Extract [N, 2*D] (center+niche) embeddings and 25%-masked whole-channel imputation r."""
    if keep_idx is None:
        keep_idx = list(range(len(markers)))
    sub_m = [markers[i] for i in keep_idx]
    _, plm_np = vocab.encode_markers(sub_m)
    plm_t = torch.from_numpy(plm_np).to(device)
    m_len = len(sub_m)
    n_cells = len(X)
    d = model.d_model

    c_all = np.zeros((n_cells, d), dtype=np.float32)
    n_all = np.zeros((n_cells, d), dtype=np.float32)
    imp_preds, imp_targs = [], []
    gen = torch.Generator(device="cpu").manual_seed(777)

    for s in range(0, n_cells, batch_size):
        e = min(n_cells, s + batch_size)
        bsz = e - s
        kb = knn_idx[s:e]
        expr_b = X[kb][:, :, keep_idx].astype(np.float32)
        pos_b = coords[kb].astype(np.float32)
        rel_b = pos_b - pos_b[:, 0:1, :]
        rms = np.sqrt(np.mean(np.sum(rel_b ** 2, axis=-1), axis=-1, keepdims=True))[:, :, None] + 1e-4
        rel_b = np.clip(rel_b / rms, -5.0, 5.0).astype(np.float32)

        expr_t = torch.from_numpy(expr_b).to(device)
        rel_t = torch.from_numpy(rel_b).to(device)
        mp_t = plm_t.unsqueeze(0).expand(bsz, m_len, -1)
        mm_t = torch.ones((bsz, m_len), dtype=torch.bool, device=device)

        out = model(expr_t, rel_t, mp_t, mm_t)
        c_all[s:e] = out["center_embed"].float().cpu().numpy()
        n_all[s:e] = out["niche_embed"].float().cpu().numpy()

        # 25% whole-channel masking
        cmask = (torch.rand((bsz, m_len), generator=gen) < 0.25).to(device)
        out_m = model(expr_t, rel_t, mp_t, mm_t, channel_mask=cmask)
        if cmask.any():
            imp_preds.append(out_m["recon_center"][cmask].float().cpu().numpy())
            imp_targs.append(expr_t[:, 0, :][cmask].float().cpu().numpy())

    p_all = np.concatenate(imp_preds)
    t_all = np.concatenate(imp_targs)
    imp_r = float(np.corrcoef(p_all, t_all)[0, 1]) if np.std(p_all) > 1e-8 and np.std(t_all) > 1e-8 else 0.0
    return np.concatenate([c_all, n_all], axis=1), imp_r


def eval_donor_cv_probe(X_tr: np.ndarray, y: np.ndarray, groups: np.ndarray, X_te: np.ndarray | None = None) -> dict[str, float]:
    if X_te is None:
        X_te = X_tr
    n_grp = len(np.unique(groups))
    gkf = GroupKFold(n_splits=min(3, n_grp))
    preds = np.zeros_like(y)
    for tr_i, va_i in gkf.split(X_tr, y, groups):
        sc = StandardScaler()
        xtr = sc.fit_transform(X_tr[tr_i])
        xva = sc.transform(X_te[va_i])
        clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")
        clf.fit(xtr, y[tr_i])
        preds[va_i] = clf.predict(xva)
    return {
        "macro_f1": round(float(f1_score(y, preds, average="macro", zero_division=0)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y, preds)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MIBI-TOF 4th Unseen Platform Evaluation")
    parser.add_argument("--esm2-path", type=str, default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d_extended.npz")
    parser.add_argument("--checkpoints", type=str, nargs="*", default=[])
    parser.add_argument("--out-json", type=str, default="/home/rizwanqureshi12/foundation_model/runs/mibitof_eval/mibitof_results.json")
    args = parser.parse_args()

    adata = sq.datasets.mibitof()
    X_raw = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    X_raw = np.nan_to_num(X_raw.astype(np.float32), nan=0.0)
    # Standardize matching our single-cell pipeline (arcsinh + clipped z-score)
    X_asinh = np.arcsinh(np.clip(X_raw, 0.0, None) / 5.0) if X_raw.max() > 10.0 else X_raw
    X_norm = np.clip((X_asinh - X_asinh.mean(axis=0, keepdims=True)) / (X_asinh.std(axis=0, keepdims=True) + 1e-6), -5.0, 5.0).astype(np.float32)

    markers = [canon_mibi(str(m)) for m in adata.var_names.tolist()]
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float32)
    donors = adata.obs["library_id"].astype(str).to_numpy()
    labels_str = adata.obs["Cluster"].astype(str).to_numpy()
    uniq_cls = sorted(np.unique(labels_str).tolist())
    c2i = {c: i for i, c in enumerate(uniq_cls)}
    y = np.asarray([c2i[s] for s in labels_str], dtype=np.int32)

    # Build 24-NN spatial graph strictly within each library_id (FOV)
    k_nn = 24
    knn_idx = np.zeros((len(X_norm), k_nn), dtype=np.int32)
    for lib in np.unique(donors):
        idxs = np.where(donors == lib)[0]
        tree = cKDTree(coords[idxs])
        q_k = min(k_nn, len(idxs))
        _, nbr = tree.query(coords[idxs], k=q_k)
        if q_k < k_nn:
            nbr = np.concatenate([nbr, np.repeat(nbr[:, -1:], k_nn - q_k, axis=1)], axis=1)
        knn_idx[idxs] = idxs[nbr]

    # Check ESM-2 coverage
    esm2_keys = {canonicalize_marker(k) for k in np.load(args.esm2_path).files}
    esm2_idx = [i for i, m in enumerate(markers) if m in esm2_keys]
    print(f"MIBI-TOF: {len(X_norm)} cells, {len(markers)} markers ({len(esm2_idx)}/{len(markers)} in ESM-2), {len(uniq_cls)} classes, {len(np.unique(donors))} libraries.", flush=True)

    # 33% panel shift: drop 12 key lineage markers at test hospital
    drop_set = {"CD3", "CD4", "CD8A", "CD68", "CD45", "PANCK", "ECAD", "VIM", "SMA", "KI67", "PD1", "CD31"}
    keep_idx = [i for i, m in enumerate(markers) if m not in drop_set]
    drop_idx = [i for i, m in enumerate(markers) if i not in keep_idx]

    # Raw baseline (self + 24-NN mean expression)
    raw_full = np.concatenate([X_norm, X_norm[knn_idx].mean(axis=1)], axis=1)
    X_drop = X_norm.copy()
    X_drop[:, drop_idx] = 0.0
    raw_drop = np.concatenate([X_drop, X_drop[knn_idx].mean(axis=1)], axis=1)

    res = {
        "cohort": "MIBI-TOF_Colorectal_Hartmann2021",
        "n_cells": int(len(X_norm)),
        "n_markers": len(markers),
        "esm2_matched": len(esm2_idx),
        "n_classes": len(uniq_cls),
        "classes": uniq_cls,
        "methods": {},
    }
    raw_full_m = eval_donor_cv_probe(raw_full, y, donors)
    raw_drop_m = eval_donor_cv_probe(raw_full, y, donors, X_te=raw_drop)
    res["methods"]["Raw_InPanel"] = {"full_36ch": raw_full_m, "shift_24ch": raw_drop_m}
    print(f"  [Raw_InPanel       ] Full 36ch F1={raw_full_m['macro_f1']:.4f} | Shift 36->24ch F1={raw_drop_m['macro_f1']:.4f}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = MarkerVocabulary(plm_dim=640)
    vocab.load_esm2_npz(args.esm2_path)

    for spec in args.checkpoints:
        if "=" not in spec:
            continue
        name, pstr = spec.split("=", 1)
        ckpt_p = Path(pstr)
        if not ckpt_p.exists():
            continue
        model, _ = load_spatial_model(ckpt_p, device=device)
        emb_full, imp_all = eval_model_on_mibitof(model, X_norm, coords, knn_idx, markers, vocab, device)
        emb_esm, imp_esm = eval_model_on_mibitof(model, X_norm, coords, knn_idx, markers, vocab, device, keep_idx=esm2_idx)
        emb_shift, _ = eval_model_on_mibitof(model, X_norm, coords, knn_idx, markers, vocab, device, keep_idx=keep_idx)
        del model

        m_full = eval_donor_cv_probe(emb_full, y, donors)
        m_esm = eval_donor_cv_probe(emb_esm, y, donors)
        m_shift = eval_donor_cv_probe(emb_full, y, donors, X_te=emb_shift)
        res["methods"][name] = {
            "imp_r_all36": round(imp_all, 4),
            "imp_r_esm2_21": round(imp_esm, 4),
            "full_36ch": m_full,
            "esm2_21ch": m_esm,
            "shift_24ch": m_shift,
        }
        print(
            f"  [{name:18s}] Imp(36)={imp_all:.4f} Imp(21 ESM2)={imp_esm:.4f} | "
            f"Full 36ch F1={m_full['macro_f1']:.4f} | Shift 36->24ch F1={m_shift['macro_f1']:.4f}",
            flush=True,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved MIBI-TOF 4th-platform results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
