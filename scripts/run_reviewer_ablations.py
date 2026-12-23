#!/usr/bin/env python3
"""Reviewer-Proofing Ablation Suite for SpatialCL-KD (Single-Cell + Raw Pixel).

Runs four rigorous robustness experiments with incremental JSON saving & clean resume:
  1. Single-Cell Stage-Order Sensitivity (3 seeds):
     - Reversed arrival order: IMC -> CODEX -> CycIF Brain -> CycIF CRC
     - Interleaved arrival order: CODEX -> IMC -> CycIF Brain -> CycIF CRC
     Compares naive_ft, full_rank_kd (LwF), and spatial_cl_kd:r32 (Ours).
  2. Single-Cell SVD Rank-r Sensitivity Sweep (3 seeds):
     - spatial_cl_kd across r in {8, 16, 32, 64, 128}
  3. 3-Seed SpatialCL-KD-Base (9.73M, d=384, L=6, r=48, 35k cells/cohort):
     - Seeds 42 (reused if cached), 43, 44 -> eliminates single-seed caveat in Table 2.
  4. 3-Seed + Reversed-Order 5-Stage Continual Pixel Benchmark (SpatialCL-KD-Img, 4.37M):
     - Forward 5-stage (Bodenmiller -> IMMUcan -> Desharnais -> Sorin -> CycIF) x 3 seeds
       with paired t-test vs. Naive FT and Full-Rank LwF.
     - Reversed 5-stage (CycIF 8ch -> Sorin 15ch -> Desharnais 15ch -> IMMUcan 38ch -> Bodenmiller 38ch)
       testing optical-to-IMC panel expansion (seed 42).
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

import numpy as np
import pandas as pd
from scipy import stats
import tifffile
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from spatial_kd.single_cell.continual import run_continual_method
from spatial_kd.single_cell.data import CONTINUAL_STAGES

from run_immucan_and_5stage_cl import (
    CYCIF_TO_CANON,
    IMMUCAN_38_CANON,
    LUAD_SHARED_IDX,
    LUSC_SHARED_IDX,
    SHARED_LUNG_MARKERS,
    center_crop_hw,
    eval_whole_channel_student,
    extract_crops,
    load_immucan_v3_metadata,
    load_student,
    standardize_multiplex_stack,
    train_continual_stage,
)


def make_permuted_stages(indices: list[int]) -> list[dict[str, Any]]:
    out = []
    for new_id, orig_i in enumerate(indices, start=1):
        st = dict(CONTINUAL_STAGES[orig_i])
        st["stage_id"] = new_id
        out.append(st)
    return out


REVERSED_STAGES = make_permuted_stages([3, 2, 1, 0])      # IMC -> CODEX -> CycIF Brain -> CycIF CRC
INTERLEAVED_STAGES = make_permuted_stages([2, 3, 1, 0])   # CODEX -> IMC -> CycIF Brain -> CycIF CRC

SC_KEYS = [
    "zs_skin_ct_f1",
    "zs_skin_imp_r",
    "seen_ct_f1_mean",
    "breast_subtype2_f1",
    "brain_treatment_f1",
    "bwt_imp_r",
    "bwt_ct_f1",
    "batch_integration",
    "composite_score",
]


def summarize_sc_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_seeds": len(runs),
        "params_m": round(float(np.mean([r["summary"]["params_m"] for r in runs])), 2),
        "peak_vram_mb": round(float(np.mean([r["summary"]["peak_vram_mb"] for r in runs])), 1),
    }
    for k in SC_KEYS:
        vals = [float(r["summary"].get(k, 0.0)) for r in runs]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
        out[f"{k}_vals"] = [round(v, 4) for v in vals]
    return out


def run_or_load_sc(
    method_spec: str,
    shard_dir: Path,
    out_dir: Path,
    esm2_path: Path,
    seed: int,
    custom_stages: list[dict[str, Any]] | None = None,
    d_model: int = 256,
    depth: int = 5,
    max_cells_per_cohort: int = 16000,
    max_eval_cells: int = 2000,
    epochs_per_stage: int = 4,
    lr: float = 4e-4,
    fallback_cache_report: Path | None = None,
) -> dict[str, Any]:
    run_name = method_spec.replace(":", "_")
    cached = out_dir / run_name / "report.json"
    if cached.exists():
        print(f"  [RESUME] {cached}", flush=True)
        return json.loads(cached.read_text(encoding="utf-8"))
    if fallback_cache_report is not None and fallback_cache_report.exists():
        print(f"  [REUSE EXISTING] {fallback_cache_report}", flush=True)
        return json.loads(fallback_cache_report.read_text(encoding="utf-8"))
    print(f"  [RUN] {method_spec} seed={seed} -> {out_dir}", flush=True)
    return run_continual_method(
        method_spec=method_spec,
        shard_dir=shard_dir,
        output_dir=out_dir,
        esm2_path=str(esm2_path),
        d_model=d_model,
        depth=depth,
        num_heads=8,
        k_neighbors=24,
        max_cells_per_cohort=max_cells_per_cohort,
        max_eval_cells=max_eval_cells,
        epochs_per_stage=epochs_per_stage,
        batch_size=96,
        lr=lr,
        seed=seed,
        custom_stages=custom_stages,
    )


def run_pixel_ablations(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    zroot = Path(args.zenodo_root)
    bm_dir = Path(args.bodenmiller_dir)
    cy_dir = Path(args.cycif_dir)
    esm_npz = np.load(args.esm2_path, allow_pickle=False)
    esm_dict = {k: esm_npz[k].astype(np.float32) for k in esm_npz.files}

    def _esm_unit(names: list[str]) -> np.ndarray:
        m = np.stack([esm_dict[n] for n in names], axis=0)
        return (m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)

    esm38 = _esm_unit(IMMUCAN_38_CANON)
    esm15 = _esm_unit(SHARED_LUNG_MARKERS)

    # Load all 5 pixel stages once
    s1_tr_l, s1_va_l = [], []
    for tif in sorted((bm_dir / "img").rglob("*.tiff")):
        pat = tif.name.split("_")[0]
        arr = standardize_multiplex_stack(tifffile.imread(tif)[:38])
        cr = extract_crops(arr, 128, 128)
        if pat in ("Patient1", "Patient2", "Patient3"):
            s1_tr_l.append(cr)
        elif pat == "Patient4":
            s1_va_l.append(cr)
    s1_train = np.concatenate(s1_tr_l, axis=0)
    s1_val = np.concatenate(s1_va_l, axis=0)[:16]

    im_root = zroot / "immucan_2025"
    v3_df = load_immucan_v3_metadata(im_root / "sce_labelled_V3.rds")
    v3_imgs = sorted(v3_df["image"].unique().tolist())
    v3_set = set(v3_imgs)
    s2_tr_l, s2_va_l = [], []
    for p in [x for x in sorted((im_root / "img").glob("*.tiff")) if x.name not in v3_set][:32]:
        st = standardize_multiplex_stack(tifffile.imread(p)[:38])
        s2_tr_l.append(extract_crops(center_crop_hw(st, 256), 128, 128))
    for img_name in v3_imgs[:16]:
        st = standardize_multiplex_stack(tifffile.imread(im_root / "img" / img_name)[:38])
        s2_va_l.append(extract_crops(center_crop_hw(st, 128), 128, 128))
    s2_train = np.concatenate(s2_tr_l, axis=0)
    s2_val = np.concatenate(s2_va_l, axis=0)

    d_root = zroot / "desharnais_2025/LUSC_LUADzenodo"
    luad_t = sorted((d_root / "LUADTif").glob("*.tif*"))
    lusc_t = sorted((d_root / "LUSCTif").glob("*.tif*"))
    s3_tr_l, s3_va_l = [], []
    for p, ci in [(x, LUAD_SHARED_IDX) for x in luad_t[:16]] + [(x, LUSC_SHARED_IDX) for x in lusc_t[:16]]:
        s3_tr_l.append(extract_crops(center_crop_hw(standardize_multiplex_stack(tifffile.imread(p)[ci]), 256), 128, 128))
    for p, ci in [(x, LUAD_SHARED_IDX) for x in luad_t[80:88]] + [(x, LUSC_SHARED_IDX) for x in lusc_t[80:88]]:
        s3_va_l.append(extract_crops(center_crop_hw(standardize_multiplex_stack(tifffile.imread(p)[ci]), 128), 128, 128))
    s3_train, s3_val = np.concatenate(s3_tr_l, axis=0), np.concatenate(s3_va_l, axis=0)

    s_tifs = sorted((zroot / "sorin_2023/LungData/LUAD_IMC_MaskTif").glob("*.tif*"))
    s4_tr_l = [extract_crops(center_crop_hw(standardize_multiplex_stack(tifffile.imread(p)[LUAD_SHARED_IDX]), 256), 128, 128) for p in s_tifs[:32]]
    s4_va_l = [extract_crops(center_crop_hw(standardize_multiplex_stack(tifffile.imread(p)[LUAD_SHARED_IDX]), 128), 128, 128) for p in s_tifs[300:316]]
    s4_train, s4_val = np.concatenate(s4_tr_l, axis=0), np.concatenate(s4_va_l, axis=0)

    m_df = pd.read_csv(cy_dir / "markers.csv")
    cyc_imgs = {int(c): tifffile.imread(cy_dir / "raw" / f"exemplar-001-cycle-{int(c):02d}.ome.tiff") for c in sorted(m_df["cycle_number"].unique())}
    cy_chs, cy_names = [], []
    for cyc in sorted(cyc_imgs.keys()):
        sub = m_df[m_df["cycle_number"] == cyc].reset_index(drop=True)
        for ci, row in sub.iterrows():
            mk = str(row["marker_name"]).strip()
            if mk in CYCIF_TO_CANON:
                cy_chs.append(cyc_imgs[cyc][ci])
                cy_names.append(CYCIF_TO_CANON[mk])
    cy_stack = standardize_multiplex_stack(np.stack(cy_chs, axis=0))
    esm8 = _esm_unit(cy_names)
    s5_train = extract_crops(cy_stack[:, :, :624], 128, 96)
    s5_val = extract_crops(cy_stack[:, :, 656:], 128, 112)[:16]

    base_ckpt = load_student(Path(args.student_ckpt), device)
    s1_init_r, _ = eval_whole_channel_student(base_ckpt, s1_val, esm38, device, max_channels=10)

    def _eval_all(m) -> dict[str, float]:
        r1, _ = eval_whole_channel_student(m, s1_val, esm38, device, max_channels=10)
        r2, _ = eval_whole_channel_student(m, s2_val, esm38, device, max_channels=10)
        r3, _ = eval_whole_channel_student(m, s3_val, esm15, device, max_channels=10)
        r4, _ = eval_whole_channel_student(m, s4_val, esm15, device, max_channels=10)
        r5, _ = eval_whole_channel_student(m, s5_val, esm8, device, max_channels=8)
        return {"S1_Bodenmiller": r1, "S2_IMMUcan25": r2, "S3_Desharnais25": r3, "S4_Sorin23": r4, "S5_CycIF": r5}

    # 4A. Forward 5-stage x 3 seeds
    fwd_stages = [
        ("S2_IMMUcan25", s2_train, esm38, esm38),
        ("S3_Desharnais25", s3_train, esm15, esm38),
        ("S4_Sorin23", s4_train, esm15, np.concatenate([esm38, esm15], axis=0)),
        ("S5_CycIF", s5_train, esm8, np.concatenate([esm38, esm15], axis=0)),
    ]
    fwd_by_method: dict[str, list[dict[str, Any]]] = {
        "Naive FT (Image)": [],
        "Full-Rank LwF (Image)": [],
        "SpatialCL-KD-Img (Zero-Replay VMD)": [],
    }
    for seed in args.seeds:
        for label, mode in [
            ("Naive FT (Image)", "naive_ft"),
            ("Full-Rank LwF (Image)", "full_rank_lwf"),
            ("SpatialCL-KD-Img (Zero-Replay VMD)", "spatial_cl_kd_vmd"),
        ]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = copy.deepcopy(base_ckpt).to(device)
            diag = {"S1_Bodenmiller": s1_init_r}
            for st_name, tr_c, st_esm, hist_esm in fwd_stages:
                prev_m = copy.deepcopy(m).to(device)
                m = train_continual_stage(m, prev_m, tr_c, st_esm, hist_esm, mode, device, epochs=18)
                del prev_m
                cur = _eval_all(m)
                diag[st_name] = cur[st_name]
            fin = cur
            bwts = [fin[k] - diag[k] for k in ("S1_Bodenmiller", "S2_IMMUcan25", "S3_Desharnais25", "S4_Sorin23")]
            mean_bwt = float(np.mean(bwts))
            mean_imc = float(np.mean([fin[k] for k in ("S1_Bodenmiller", "S2_IMMUcan25", "S3_Desharnais25", "S4_Sorin23")]))
            rec = {
                "seed": seed,
                "mean_bwt_s1_s4": round(mean_bwt, 4),
                "mean_final_imc_r": round(mean_imc, 4),
                "final_cycif_r": round(fin["S5_CycIF"], 4),
                "final": {k: round(v, 4) for k, v in fin.items()},
            }
            fwd_by_method[label].append(rec)
            print(f"  [Pixel Fwd seed={seed}] {label}: BWT={mean_bwt:+.4f}, MeanIMC={mean_imc:.4f}, CycIF={fin['S5_CycIF']:.4f}", flush=True)

    fwd_agg = {}
    for label, recs in fwd_by_method.items():
        b_vals = [r["mean_bwt_s1_s4"] for r in recs]
        i_vals = [r["mean_final_imc_r"] for r in recs]
        c_vals = [r["final_cycif_r"] for r in recs]
        fwd_agg[label] = {
            "mean_bwt_mean": round(float(np.mean(b_vals)), 4),
            "mean_bwt_std": round(float(np.std(b_vals, ddof=1)) if len(b_vals) > 1 else 0.0, 4),
            "mean_final_imc_mean": round(float(np.mean(i_vals)), 4),
            "mean_final_imc_std": round(float(np.std(i_vals, ddof=1)) if len(i_vals) > 1 else 0.0, 4),
            "final_cycif_mean": round(float(np.mean(c_vals)), 4),
            "final_cycif_std": round(float(np.std(c_vals, ddof=1)) if len(c_vals) > 1 else 0.0, 4),
            "per_seed": recs,
        }
    pvals_pixel = {}
    ours_b = [r["mean_bwt_s1_s4"] for r in fwd_by_method["SpatialCL-KD-Img (Zero-Replay VMD)"]]
    for comp in ("Naive FT (Image)", "Full-Rank LwF (Image)"):
        comp_b = [r["mean_bwt_s1_s4"] for r in fwd_by_method[comp]]
        if len(ours_b) >= 2:
            _, pv = stats.ttest_rel(ours_b, comp_b)
            pvals_pixel[f"bwt_vs_{comp}"] = float(pv)

    # 4B. Reversed 5-stage Pixel Order (Optical CycIF 8ch -> Sorin 15ch -> Desharnais 15ch -> IMMUcan 38ch -> Bodenmiller 38ch)
    print("\n  Running Reversed 5-stage Pixel Order (Optical CycIF 8ch -> Lung 15ch -> Pan-Cancer IMC 38ch)...", flush=True)
    # Train shared Stage 1 CycIF base from scratch-initialized distilled weights
    torch.manual_seed(42)
    np.random.seed(42)
    cy_init_m = train_continual_stage(copy.deepcopy(base_ckpt).to(device), None, s5_train, esm8, None, "naive_ft", device, epochs=18)
    s5_init_r = _eval_all(cy_init_m)["S5_CycIF"]
    rev_stages = [
        ("S4_Sorin23", s4_train, esm15, esm8),
        ("S3_Desharnais25", s3_train, esm15, np.concatenate([esm8, esm15], axis=0)),
        ("S2_IMMUcan25", s2_train, esm38, np.concatenate([esm8, esm15], axis=0)),
        ("S1_Bodenmiller", s1_train, esm38, np.concatenate([esm8, esm15, esm38], axis=0)),
    ]
    rev_res = {}
    for label, mode in [
        ("Naive FT (Image)", "naive_ft"),
        ("Full-Rank LwF (Image)", "full_rank_lwf"),
        ("SpatialCL-KD-Img (Zero-Replay VMD)", "spatial_cl_kd_vmd"),
    ]:
        torch.manual_seed(42)
        np.random.seed(42)
        m = copy.deepcopy(cy_init_m).to(device)
        diag = {"S5_CycIF": s5_init_r}
        for st_name, tr_c, st_esm, hist_esm in rev_stages:
            prev_m = copy.deepcopy(m).to(device)
            m = train_continual_stage(m, prev_m, tr_c, st_esm, hist_esm, mode, device, epochs=18)
            del prev_m
            cur = _eval_all(m)
            diag[st_name] = cur[st_name]
        fin = cur
        bwts = [fin[k] - diag[k] for k in ("S5_CycIF", "S4_Sorin23", "S3_Desharnais25", "S2_IMMUcan25")]
        mean_bwt = float(np.mean(bwts))
        mean_all = float(np.mean(list(fin.values())))
        rev_res[label] = {
            "mean_bwt_prev4": round(mean_bwt, 4),
            "bwt_cycif": round(fin["S5_CycIF"] - diag["S5_CycIF"], 4),
            "mean_final_all5_r": round(mean_all, 4),
            "final": {k: round(v, 4) for k, v in fin.items()},
        }
        print(f"  [Pixel Rev] {label}: MeanBWT={mean_bwt:+.4f}, BWT_CycIF={rev_res[label]['bwt_cycif']:+.4f}, MeanAll5={mean_all:.4f}", flush=True)

    return {"forward_3seed": fwd_agg, "forward_pvals": pvals_pixel, "reversed_order": rev_res}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reviewer-proofing ablations: stage order, rank-r sweep, 3-seed Base & Pixel CL.")
    p.add_argument("--shard-dir", type=str, default="/home/rizwanqureshi12/foundation_model/cache/shards")
    p.add_argument("--esm2-path", type=str, default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d.npz")
    p.add_argument("--paper-3seed-dir", type=str, default="/home/rizwanqureshi12/foundation_model/runs/paper_3seed")
    p.add_argument("--zenodo-root", type=str, default="/home/rizwanqureshi12/foundation_model/data/zenodo_imc")
    p.add_argument("--bodenmiller-dir", type=str, default="/home/rizwanqureshi12/foundation_model/data/multiplex_images/bodenmiller_imc")
    p.add_argument("--cycif-dir", type=str, default="/home/rizwanqureshi12/foundation_model/data/multiplex_images/exemplar-001")
    p.add_argument("--student-ckpt", type=str, default="/home/rizwanqureshi12/foundation_model/runs/multiplex_images/spatial_cl_kd_img_distilled.pt")
    p.add_argument("--output-dir", type=str, default="/home/rizwanqureshi12/foundation_model/runs/reviewer_ablations")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(args.shard_dir)
    esm2_path = Path(args.esm2_path)
    p3_dir = Path(args.paper_3seed_dir)
    summary_path = out_dir / "reviewer_ablations_summary.json"
    summary: dict[str, Any] = {}

    def _save() -> None:
        summary["elapsed_sec"] = round(time.time() - t0, 1)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # =========================================================================
    # 1. Reversed & Interleaved Stage-Order Sensitivity (Single-Cell, 3 Seeds)
    # =========================================================================
    print("=== [ABLATION 1] Single-Cell Stage-Order Sensitivity (Reversed & Interleaved) ===", flush=True)
    order_res: dict[str, Any] = {}
    for order_name, st_defs, order_seeds in [
        ("reversed_imc_to_cycif", REVERSED_STAGES, args.seeds),
        ("interleaved_codex_imc_cycif", INTERLEAVED_STAGES, [args.seeds[0]]),
    ]:
        order_res[order_name] = {}
        for m_spec in ("naive_ft", "full_rank_kd", "spatial_cl_kd:r32"):
            runs = []
            for s in order_seeds:
                rep = run_or_load_sc(
                    method_spec=m_spec,
                    shard_dir=shard_dir,
                    out_dir=out_dir / "stage_order" / order_name / f"seed_{s}",
                    esm2_path=esm2_path,
                    seed=s,
                    custom_stages=st_defs,
                )
                runs.append(rep)
            order_res[order_name][m_spec] = summarize_sc_runs(runs)
            print(
                f"  [{order_name}] {m_spec}: Composite={order_res[order_name][m_spec]['composite_score_mean']:.4f} "
                f"± {order_res[order_name][m_spec]['composite_score_std']:.4f}, "
                f"BWT_imp={order_res[order_name][m_spec]['bwt_imp_r_mean']:+.3f}, "
                f"ZS_F1={order_res[order_name][m_spec]['zs_skin_ct_f1_mean']:.3f}",
                flush=True,
            )
    summary["stage_order_single_cell"] = order_res
    _save()

    # =========================================================================
    # 2. SVD Rank-r Sensitivity Sweep (r in {8, 16, 32, 64, 128}, 3 Seeds)
    # =========================================================================
    print("\n=== [ABLATION 2] SVD Rank-r Sensitivity Sweep (r in {8, 16, 32, 64, 128}) ===", flush=True)
    rank_res: dict[str, Any] = {}
    for r_val in (8, 16, 32, 64, 128):
        m_spec = f"spatial_cl_kd:r{r_val}"
        runs = []
        for s in args.seeds:
            fb = p3_dir / f"seed_{s}" / "spatial_cl_kd_r32" / "report.json" if r_val == 32 else None
            rep = run_or_load_sc(
                method_spec=m_spec,
                shard_dir=shard_dir,
                out_dir=out_dir / "rank_sweep" / f"seed_{s}",
                esm2_path=esm2_path,
                seed=s,
                fallback_cache_report=fb,
            )
            runs.append(rep)
        rank_res[f"r{r_val}"] = summarize_sc_runs(runs)
        print(
            f"  [rank r={r_val}] Composite={rank_res[f'r{r_val}']['composite_score_mean']:.4f} "
            f"± {rank_res[f'r{r_val}']['composite_score_std']:.4f}, "
            f"ZS_F1={rank_res[f'r{r_val}']['zs_skin_ct_f1_mean']:.3f}, "
            f"ZS_Imp={rank_res[f'r{r_val}']['zs_skin_imp_r_mean']:.3f}, "
            f"BWT={rank_res[f'r{r_val}']['bwt_imp_r_mean']:+.3f}",
            flush=True,
        )
    summary["rank_sweep_single_cell"] = rank_res
    _save()

    # =========================================================================
    # 3. 3-Seed Scaled SpatialCL-KD-Base (9.73M, d=384, L=6, r=48, 35k cells)
    # =========================================================================
    print("\n=== [ABLATION 3] 3-Seed Scaled SpatialCL-KD-Base (9.73M) ===", flush=True)
    base_runs = []
    for s in args.seeds:
        fb = p3_dir / "scaled_base" / "spatial_cl_kd_r48" / "report.json" if s == 42 else None
        rep = run_or_load_sc(
            method_spec="spatial_cl_kd:r48",
            shard_dir=shard_dir,
            out_dir=out_dir / "scaled_base_3seed" / f"seed_{s}",
            esm2_path=esm2_path,
            seed=s,
            d_model=384,
            depth=6,
            max_cells_per_cohort=35000,
            max_eval_cells=2500,
            epochs_per_stage=5,
            lr=3e-4,
            fallback_cache_report=fb,
        )
        base_runs.append(rep)
    summary["scaled_base_3seed"] = summarize_sc_runs(base_runs)
    print("  [SpatialCL-KD-Base 3-seed]:", summary["scaled_base_3seed"], flush=True)
    _save()

    # =========================================================================
    # 4. 3-Seed + Reversed-Order 5-Stage Continual Pixel Benchmark (4.37M)
    # =========================================================================
    print("\n=== [ABLATION 4] 3-Seed & Reversed-Order 5-Stage Continual Pixel Benchmark ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary["pixel_5stage_ablations"] = run_pixel_ablations(args, device)
    _save()

    print(f"\nALL REVIEWER ABLATIONS COMPLETE in {summary['elapsed_sec']}s! Saved to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
