#!/usr/bin/env python3
"""Sprint 2 Reviewer-Proofing Suite: MAPS Baseline, Adapter CL, Panel-Overlap Sweep & 10-Stage Stream.

Implements the remaining four reviewer-requested benchmarks with incremental JSON saving:
  S1. MAPS-Style Supervised Tabular Proteomics MLP Cell-Typing Baseline (Shaban et al., Nat. Commun. 2024)
      - 100% CPU (~30s), evaluated on all 4 labeled cell-typing cohorts (plus 22-class breast subtype2)
        with 1,000-resample FOV-level bootstrap 95% CIs and a 25%-missing-marker robustness check.
  S2. LoRA / Adapter-Based Continual Learning Baseline (`adapter_cl`, 3 seeds):
      - Freezes backbone after Stage 1 and learns lightweight rank-12 ESM-2 panel-routed adapters per stage.
  S3. Controlled Panel-Overlap Sweep (`0%`, `50%`, `90%` shared markers between Stage 1 & Stage 2; synthetic):
      - Compares Naive FT, LwF, GPM, VMD-only, and VMD+Orth as inter-stage schema overlap drops to 0% (disjoint!).
  S4. 10-Stage Synthetic Pseudo-Hospital Continual Stream (explicitly labeled synthetic):
      - Partitions the 6 training cohorts by FOVs into 10 sequential hospital arrivals with heterogeneous
        18-26 marker panels, tracking BWT and zero-shot emergence across 10 continual stages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from spatial_kd.data.marker_vocab import canonicalize_marker
from spatial_kd.single_cell.continual import run_continual_method
from spatial_kd.single_cell.data import CONTINUAL_STAGES, ZERO_SHOT_COHORT


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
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


# =============================================================================
# S1: MAPS-Style Supervised Tabular Proteomics MLP (Shaban et al., Nat Commun 2024)
# =============================================================================
class MAPSCellTyper(nn.Module):
    """4-layer tabular MLP following MAPS (Linear -> LayerNorm -> ReLU -> Dropout)."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_maps_cohort(
    shard_dir: Path,
    cohort_name: str,
    label_key: str = "cell_type",
    max_train: int = 16000,
    max_val: int = 2000,
    seed: int = 42,
    epochs: int = 25,
) -> dict[str, Any]:
    """Train & evaluate MAPS MLP on single-cell + 24-NN neighborhood mean marker expression."""
    z_tr = np.load(shard_dir / f"{cohort_name}_train.npz", allow_pickle=False)
    z_va = np.load(shard_dir / f"{cohort_name}_val.npz", allow_pickle=False)

    def _build_feats(z, max_n: int, rng_seed: int):
        X = z["X"].astype(np.float32)
        knn = z["knn_idx"]
        y = z[label_key] if label_key in z else np.full(len(X), -1, dtype=np.int32)
        fov = z["fov_id"] if "fov_id" in z else np.zeros(len(X), dtype=np.int32)
        valid = np.where(y >= 0)[0]
        rng = np.random.default_rng(rng_seed)
        if len(valid) > max_n:
            valid = rng.choice(valid, size=max_n, replace=False)
            valid.sort()
        x_self = X[valid]
        x_niche = X[knn[valid, :24]].mean(axis=1)
        return np.concatenate([x_self, x_niche], axis=1), y[valid], fov[valid], X.shape[1]

    Xtr, ytr, _, m_dim = _build_feats(z_tr, max_train, seed)
    Xva, yva, fov_va, _ = _build_feats(z_va, max_val, 999)

    classes = np.intersect1d(np.unique(ytr), np.unique(yva))
    if len(classes) < 2:
        return {"error": "insufficient_classes"}
    c2i = {int(c): i for i, c in enumerate(classes)}
    mtr = np.isin(ytr, classes)
    mva = np.isin(yva, classes)
    Xtr, ytr = Xtr[mtr], np.asarray([c2i[int(v)] for v in ytr[mtr]], dtype=np.int64)
    Xva, yva, fov_va = Xva[mva], np.asarray([c2i[int(v)] for v in yva[mva]], dtype=np.int64), fov_va[mva]

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr).astype(np.float32)
    Xva_s = scaler.transform(Xva).astype(np.float32)

    # Class-balanced inverse-sqrt weights (matching MAPS imbalance handling)
    counts = np.bincount(ytr, minlength=len(classes)).astype(np.float32)
    weights = (counts.sum() / np.maximum(counts, 1.0)) ** 0.5
    weights = weights / weights.mean()

    torch.manual_seed(seed)
    model = MAPSCellTyper(Xtr_s.shape[1], len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(ytr)), batch_size=256, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xva_s)).argmax(dim=-1).numpy()
    f1_full = float(f1_score(yva, pred, average="macro", zero_division=0))
    bacc_full = float(balanced_accuracy_score(yva, pred))

    # FOV-level 1000-resample bootstrap 95% CI
    uniq_fovs = np.unique(fov_va)
    ci95 = [f1_full, f1_full]
    if len(uniq_fovs) >= 3:
        rng_b = np.random.default_rng(123)
        fov_idx_map = {f: np.where(fov_va == f)[0] for f in uniq_fovs}
        boots = []
        for _ in range(1000):
            chosen_f = rng_b.choice(uniq_fovs, size=len(uniq_fovs), replace=True)
            idx_b = np.concatenate([fov_idx_map[f] for f in chosen_f])
            boots.append(float(f1_score(yva[idx_b], pred[idx_b], average="macro", zero_division=0)))
        ci95 = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]

    # 25% missing-marker panel-shift stress test (zero-filled missing markers at inference)
    rng_m = np.random.default_rng(seed + 55)
    drop_m = rng_m.choice(m_dim, size=max(1, m_dim // 4), replace=False)
    Xva_drop = Xva_s.copy()
    Xva_drop[:, drop_m] = 0.0
    Xva_drop[:, m_dim + drop_m] = 0.0
    with torch.no_grad():
        pred_drop = model(torch.from_numpy(Xva_drop)).argmax(dim=-1).numpy()
    f1_drop25 = float(f1_score(yva, pred_drop, average="macro", zero_division=0))

    return {
        "n_classes": int(len(classes)),
        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),
        "macro_f1": round(f1_full, 4),
        "macro_f1_ci95": ci95,
        "balanced_acc": round(bacc_full, 4),
        "macro_f1_drop25pct": round(f1_drop25, 4),
    }


def build_overlap_stages(shard_dir: Path, overlap_frac: float, panel_size: int = 18) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct controlled 3-stage continual stream with exact Stage1<->Stage2 marker overlap (0%, 50%, 90%)."""
    c1 = "CODEX_human_Intestine_Intestine_Hickey_35"
    c2 = "CODEX_human_Brain_glioma_f9hfcfyt93-1"
    c3 = "IMC_human_Breast_breast_Cords-33"

    m1 = [canonicalize_marker(str(m)) for m in np.load(shard_dir / f"{c1}_train.npz")["markers"].tolist()]
    m2 = [canonicalize_marker(str(m)) for m in np.load(shard_dir / f"{c2}_train.npz")["markers"].tolist()]
    m3 = [canonicalize_marker(str(m)) for m in np.load(shard_dir / f"{c3}_train.npz")["markers"].tolist()]

    shared_12 = sorted(set(m1) & set(m2))
    only_1 = sorted(set(m1) - set(m2))
    only_2 = sorted(set(m2) - set(m1))

    # Pick effective panel_size bounded by available disjoint markers for 0% overlap
    eff_size = min(panel_size, len(only_1), len(only_2), len(shared_12))
    eff_size = max(10, eff_size)
    n_shared = int(round(eff_size * overlap_frac))
    n_disjoint = eff_size - n_shared

    p1 = shared_12[:n_shared] + only_1[:n_disjoint]
    p2 = shared_12[:n_shared] + only_2[:n_disjoint]
    actual_overlap = len(set(p1) & set(p2)) / float(max(1, len(p1)))

    stages = [
        {"stage_id": 1, "name": f"ov{int(overlap_frac*100)}_s1_intestine", "cohorts": [c1], "include_markers": p1},
        {"stage_id": 2, "name": f"ov{int(overlap_frac*100)}_s2_glioma",    "cohorts": [c2], "include_markers": p2},
        {"stage_id": 3, "name": f"ov{int(overlap_frac*100)}_s3_breast",    "cohorts": [c3], "include_markers": m3},
    ]
    meta = {
        "target_overlap": overlap_frac,
        "actual_overlap": round(actual_overlap, 3),
        "panel_size": len(p1),
        "stage1_markers": p1,
        "stage2_markers": p2,
    }
    return stages, meta


def build_10stage_pseudo_hospital_stream(shard_dir: Path, seed: int = 42) -> list[dict[str, Any]]:
    """Explicitly synthetic 10-stage pseudo-hospital stream partitioning the 6 cohorts by FOVs + random panel subsets."""
    rng = np.random.default_rng(seed)
    all_cohorts = [c for st in CONTINUAL_STAGES for c in st["cohorts"]]
    # Split 4 largest cohorts into 2 hospital shards each (8) + 2 smaller cohorts (2) = 10 distinct hospitals!
    split_plan = [
        ("CycIF_human_Intestine_intestine_LinCell-10", 2, 18),
        ("CycIF_human_Brain_glioma_Coy-11",            2, 22),
        ("CODEX_human_Intestine_Intestine_Hickey_35",  2, 24),
        ("CODEX_human_Brain_glioma_f9hfcfyt93-1",      2, 26),
        ("IMC_human_Bladder_genitourinary_ElingSchulz-28", 1, 24),
        ("IMC_human_Breast_breast_Cords-33",               1, 24),
    ]
    stages: list[dict[str, Any]] = []
    # Interleave hospitals across platforms/organs to create a realistic 10-hospital stream
    raw_hospitals = []
    for cname, n_splits, panel_k in split_plan:
        z = np.load(shard_dir / f"{cname}_train.npz", allow_pickle=False)
        fovs = sorted(np.unique(z["fov_id"]).tolist())
        markers = [canonicalize_marker(str(m)) for m in z["markers"].tolist()]
        chunks = np.array_split(fovs, n_splits)
        for part_i, ch in enumerate(chunks):
            k_pick = min(panel_k, len(markers))
            sub_m = sorted(rng.choice(markers, size=k_pick, replace=False).tolist())
            raw_hospitals.append((part_i, cname, [int(f) for f in ch.tolist()], sub_m))

    # Interleave part 0 of all cohorts, then part 1 of split cohorts -> 10 stages with repeating organs & new panels!
    raw_hospitals.sort(key=lambda x: x[0])
    for idx, (part_i, cname, fov_list, sub_m) in enumerate(raw_hospitals, start=1):
        stages.append(
            {
                "stage_id": idx,
                "name": f"hosp{idx:02d}_{cname[:14]}_p{part_i}",
                "cohorts": [cname],
                "fov_whitelist": fov_list,
                "include_markers": sub_m,
            }
        )
    return stages


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint 2 Baselines & Stress Tests")
    parser.add_argument("--shard-dir", type=str, default="/home/rizwanqureshi12/foundation_model/cache/shards")
    parser.add_argument("--esm2-path", type=str, default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d_extended.npz")
    parser.add_argument("--work-dir", type=str, default="/home/rizwanqureshi12/foundation_model/runs/sprint2_stress")
    parser.add_argument("--out-json", type=str, default="/home/rizwanqureshi12/foundation_model/runs/sprint2_stress/sprint2_summary.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--parts", type=str, nargs="+", default=["S1", "S2", "S3", "S4"])
    args = parser.parse_args()

    shard_dir = Path(args.shard_dir)
    work_dir = Path(args.work_dir)
    out_json = Path(args.out_json)
    work_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    if out_json.exists():
        results = json.loads(out_json.read_text(encoding="utf-8"))
    for k in ("S1_maps_mlp", "S2_adapter_cl", "S3_panel_overlap_sweep", "S4_10stage_hospital_stream"):
        results.setdefault(k, {})

    # =========================================================================
    # S1: MAPS-Style Supervised Tabular MLP Cell-Typing Baseline (CPU, ~30s)
    # =========================================================================
    if "S1" in args.parts:
        print("\n=== [S1] MAPS-Style Supervised Tabular MLP Cell-Typing Baseline (CPU) ===", flush=True)
        maps_targets = [
            ("ZS_Skin_CTCL",          ZERO_SHOT_COHORT,                                  "cell_type"),
            ("CODEX_Intestine_Hickey","CODEX_human_Intestine_Intestine_Hickey_35",       "cell_type"),
            ("IMC_Bladder_Eling",     "IMC_human_Bladder_genitourinary_ElingSchulz-28",  "cell_type"),
            ("IMC_Breast_Coarse",     "IMC_human_Breast_breast_Cords-33",                "cell_type"),
            ("IMC_Breast_Subtype2",   "IMC_human_Breast_breast_Cords-33",                "subtype"),
        ]
        for label, cname, lkey in maps_targets:
            if label in results["S1_maps_mlp"]:
                print(f"  [SKIP] {label} (cached)", flush=True)
                continue
            per_seed = []
            for s in args.seeds:
                per_seed.append(run_maps_cohort(shard_dir, cname, label_key=lkey, seed=s))
            f1s = [r["macro_f1"] for r in per_seed]
            f1d = [r["macro_f1_drop25pct"] for r in per_seed]
            results["S1_maps_mlp"][label] = {
                "n_classes": per_seed[0]["n_classes"],
                "macro_f1_mean": round(float(np.mean(f1s)), 4),
                "macro_f1_std": round(float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0, 4),
                "macro_f1_ci95_seed42": per_seed[0]["macro_f1_ci95"],
                "macro_f1_drop25pct_mean": round(float(np.mean(f1d)), 4),
                "per_seed": per_seed,
            }
            _save_json(out_json, results)
            r = results["S1_maps_mlp"][label]
            print(
                f"  [MAPS] {label:22s} ({r['n_classes']:2d} cls): F1={r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f} "
                f"(95% FOV CI {r['macro_f1_ci95_seed42']}) | Drop-25% F1={r['macro_f1_drop25pct_mean']:.4f}",
                flush=True,
            )

    base_kwargs = dict(
        shard_dir=shard_dir,
        esm2_path=args.esm2_path,
        d_model=256,
        depth=5,
        num_heads=8,
        kd_rank=32,
        k_neighbors=24,
        max_cells_per_cohort=16000,
        max_eval_cells=2000,
        epochs_per_stage=4,
        batch_size=96,
        lr=4e-4,
    )
    base_off = dict(
        low_rank_backbone=True,
        use_vmd=False,
        use_svd_kd=False,
        use_full_kd=False,
        use_orth=False,
        use_jepa=False,
        use_xmodal_esm2=False,
        use_ewc=False,
        use_gpm=False,
        replay_ratio=0.0,
        save_checkpoint=False,
    )

    # =========================================================================
    # S2: LoRA / Adapter-Based Continual Learning Baseline (3 seeds)
    # =========================================================================
    if "S2" in args.parts:
        print("\n=== [S2] LoRA / Adapter-Based Continual Learning Baseline (`adapter_cl`) ===", flush=True)
        sec = results["S2_adapter_cl"]
        sec.setdefault("adapter_cl_lr", {"per_seed": {}})
        for s in args.seeds:
            sk = str(s)
            if sk in sec["adapter_cl_lr"]["per_seed"]:
                print(f"  [SKIP] adapter_cl_lr seed={s}", flush=True)
                continue
            print(f"  [RUN] adapter_cl_lr seed={s} ...", flush=True)
            rep = run_continual_method(
                method_spec="adapter_cl",
                output_dir=work_dir / "S2_adapter_cl" / f"seed_{s}",
                seed=s,
                ablation_cfg={**base_off, "use_adapters": True},
                **base_kwargs,
            )
            sec["adapter_cl_lr"]["per_seed"][sk] = rep["summary"]
            rows = list(sec["adapter_cl_lr"]["per_seed"].values())
            sec["adapter_cl_lr"]["aggregate"] = {
                k: _agg(rows, k)
                for k in ("zs_skin_ct_f1", "zs_skin_imp_r", "seen_ct_f1_mean", "bwt_imp_r", "scib_overall", "composite_score")
            }
            _save_json(out_json, results)
            sm = rep["summary"]
            print(
                f"  [DONE] adapter_cl_lr seed={s}: ZS_F1={sm['zs_skin_ct_f1']:.3f} ZS_Imp={sm['zs_skin_imp_r']:.3f} "
                f"BWT={sm['bwt_imp_r']:+.3f} scIB={sm['scib_overall']:.3f} Comp={sm['composite_score']:.4f}",
                flush=True,
            )

    # =========================================================================
    # S3: Controlled Panel-Overlap Sweep (0%, 50%, 90% Shared Markers; Synthetic)
    # =========================================================================
    if "S3" in args.parts:
        print("\n=== [S3] Controlled Panel-Overlap Sweep (0%, 50%, 90% Shared Markers) ===", flush=True)
        methods_s3 = [
            ("naive_ft_lr",      "naive_ft_lr",      {**base_off}),
            ("lwf_full_kd_lr",   "lwf_full_kd_lr",   {**base_off, "use_full_kd": True}),
            ("gpm_lr",           "gpm_lr",           {**base_off, "use_gpm": True}),
            ("vmd_only_lr",      "vmd_only_lr",      {**base_off, "use_vmd": True}),
            ("vmd_plus_orth_lr", "vmd_plus_orth_lr", {**base_off, "use_vmd": True, "use_orth": True}),
            ("vmd_plus_svd_lr",  "vmd_plus_svd_lr",  {**base_off, "use_vmd": True, "use_svd_kd": True}),
        ]
        for ov in (0.0, 0.5, 0.9):
            ov_key = f"overlap_{int(ov*100)}pct"
            stages, meta = build_overlap_stages(shard_dir, ov, panel_size=18)
            results["S3_panel_overlap_sweep"].setdefault(ov_key, {"meta": meta, "methods": {}})
            print(f"\n--- {ov_key} (actual overlap={meta['actual_overlap']}, M={meta['panel_size']}) ---", flush=True)
            for mname, mspec, cfg in methods_s3:
                if mname in results["S3_panel_overlap_sweep"][ov_key]["methods"]:
                    print(f"  [SKIP] {ov_key}/{mname}", flush=True)
                    continue
                print(f"  [RUN] {ov_key}/{mname} (seed=42) ...", flush=True)
                rep = run_continual_method(
                    method_spec=mspec,
                    output_dir=work_dir / "S3_overlap" / ov_key,
                    seed=42,
                    custom_stages=stages,
                    ablation_cfg=cfg,
                    **base_kwargs,
                )
                sm = rep["summary"]
                # Stage-1 Intestine retention specifically (since Stage 1 <-> Stage 2 has controlled overlap!)
                s1_init = rep["stages"][0]["cohorts"].get(stages[0]["cohorts"][0], {}).get("imputation_r", 0.0)
                s1_fin = rep["stages"][-1]["cohorts"].get(stages[0]["cohorts"][0], {}).get("imputation_r", 0.0)
                sm["s1_intestine_init_r"] = round(float(s1_init), 4)
                sm["s1_intestine_final_r"] = round(float(s1_fin), 4)
                sm["s1_intestine_bwt_r"] = round(float(s1_fin - s1_init), 4)
                results["S3_panel_overlap_sweep"][ov_key]["methods"][mname] = sm
                _save_json(out_json, results)
                print(
                    f"  [DONE] {ov_key}/{mname:18s}: S1_BWT={sm['s1_intestine_bwt_r']:+.3f} "
                    f"(init={s1_init:.3f}->fin={s1_fin:.3f}) | BWT_All={sm['bwt_imp_r']:+.3f} "
                    f"| ZS_F1={sm['zs_skin_ct_f1']:.3f} | ZS_Imp={sm['zs_skin_imp_r']:.3f} | Comp={sm['composite_score']:.4f}",
                    flush=True,
                )

    # =========================================================================
    # S4: 10-Stage Synthetic Pseudo-Hospital Stream (Explicitly Labeled Synthetic)
    # =========================================================================
    if "S4" in args.parts:
        print("\n=== [S4] 10-Stage Synthetic Pseudo-Hospital Continual Stream ===", flush=True)
        stages_10 = build_10stage_pseudo_hospital_stream(shard_dir, seed=42)
        results["S4_10stage_hospital_stream"]["stages_meta"] = [
            {"stage_id": s["stage_id"], "name": s["name"], "cohort": s["cohorts"][0], "n_fovs": len(s["fov_whitelist"]), "n_markers": len(s["include_markers"])}
            for s in stages_10
        ]
        results["S4_10stage_hospital_stream"].setdefault("methods", {})

        methods_s4 = [
            ("naive_ft_lr",      "naive_ft_lr",      {**base_off}),
            ("lwf_full_kd_lr",   "lwf_full_kd_lr",   {**base_off, "use_full_kd": True}),
            ("gpm_lr",           "gpm_lr",           {**base_off, "use_gpm": True}),
            ("vmd_only_lr",      "vmd_only_lr",      {**base_off, "use_vmd": True}),
            ("vmd_plus_orth_lr", "vmd_plus_orth_lr", {**base_off, "use_vmd": True, "use_orth": True}),
            ("vmd_plus_svd_lr",  "vmd_plus_svd_lr",  {**base_off, "use_vmd": True, "use_svd_kd": True}),
        ]
        s4_kwargs = {**base_kwargs, "max_cells_per_cohort": 8000, "epochs_per_stage": 3}
        for mname, mspec, cfg in methods_s4:
            if mname in results["S4_10stage_hospital_stream"]["methods"]:
                print(f"  [SKIP] 10stage/{mname}", flush=True)
                continue
            print(f"  [RUN] 10stage/{mname} (seed=42) ...", flush=True)
            rep = run_continual_method(
                method_spec=mspec,
                output_dir=work_dir / "S4_10stage",
                seed=42,
                custom_stages=stages_10,
                ablation_cfg=cfg,
                **s4_kwargs,
            )
            sm = rep["summary"]
            # Store 10-stage trajectory for plotting!
            traj = []
            for st_rec in rep["stages"]:
                traj.append(
                    {
                        "stage_id": st_rec["stage_id"],
                        "zs_skin_ct_f1": round(float(st_rec["zero_shot_skin"].get("cell_type_f1", 0.0)), 4),
                        "zs_skin_imp_r": round(float(st_rec["zero_shot_skin"].get("imputation_r", 0.0)), 4),
                        "mean_seen_imp_r": round(
                            float(np.mean([v["imputation_r"] for k, v in st_rec["cohorts"].items() if k != ZERO_SHOT_COHORT])),
                            4,
                        ),
                    }
                )
            results["S4_10stage_hospital_stream"]["methods"][mname] = {"summary": sm, "trajectory": traj}
            _save_json(out_json, results)
            print(
                f"  [DONE] 10stage/{mname:18s}: ZS_F1={sm['zs_skin_ct_f1']:.3f} ZS_Imp={sm['zs_skin_imp_r']:.3f} "
                f"SeenImp={sm['seen_imp_r_mean']:.3f} BWT_Imp={sm['bwt_imp_r']:+.3f} Comp={sm['composite_score']:.4f}",
                flush=True,
            )

    print("\n================ SPRINT 2 COMPLETE ================", flush=True)


if __name__ == "__main__":
    main()
