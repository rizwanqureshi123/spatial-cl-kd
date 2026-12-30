#!/usr/bin/env python3
"""v1.3 Unified GPU Upgrade Orchestrator (Auto-Waits for Free GPU -> ~30-35 min Total).

Executes the two remaining experimental upgrades needed for the final Nature Communications /
Nature Machine Intelligence submission:
  1. Unified Adaptive Controller (`adaptive_vmd_subspace_lr` = Overlap-Gated VMD + GPM/Orth)
     across BOTH Domain 2 Disjoint Spatial Transcriptomics (3 seeds) AND Domain 1 Spatial
     Proteomics (5 seeds, saving Seed-42 checkpoints for both `vmd_plus_orth_lr` and
     `adaptive_vmd_subspace_lr`).
  2. Unified Downstream Evaluation of our actual winning `vmd_plus_orth_lr` and
     `adaptive_vmd_subspace_lr` checkpoints on:
       - Sorin LUAD IMC (N=416, Full 15ch + 15->10ch shift)
       - METABRIC Breast IMC (N=611, Full 36ch + 36->24ch shift)
       - MIBI-TOF Colorectal (N=3,309, 4th unseen platform)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from spatial_kd.single_cell.continual import run_continual_method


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


def wait_for_free_gpu(max_used_mib: int = 3000, poll_sec: int = 60) -> None:
    """Wait patiently (0% GPU) until VRAM used drops below max_used_mib (e.g. vLLM exited)."""
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            used_mib = int(out.splitlines()[0].split(",")[0].strip())
            util_pct = int(out.splitlines()[0].split(",")[1].strip())
            if used_mib <= max_used_mib:
                print(f"[GPU FREE] memory.used={used_mib} MiB, util={util_pct}% — starting v1.3 suite!", flush=True)
                return
            print(f"[WAIT] GPU busy ({used_mib} MiB used, {util_pct}% util) — sleeping {poll_sec}s...", flush=True)
        except Exception as exc:
            print(f"[warn] nvidia-smi check failed ({exc}); proceeding...", flush=True)
            return
        time.sleep(poll_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.3 Unified GPU Upgrade Orchestrator")
    parser.add_argument("--wait-for-gpu", action="store_true", help="Wait until GPU memory < 3 GiB before starting.")
    parser.add_argument("--poll-sec", type=int, default=60)
    parser.add_argument("--prot-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--st-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--shard-dir", type=str, default="/home/rizwanqureshi12/foundation_model/cache/shards")
    parser.add_argument("--esm2-path", type=str, default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d_extended.npz")
    parser.add_argument("--out-dir", type=str, default="/home/rizwanqureshi12/foundation_model/runs/v13_unified")
    args = parser.parse_args()

    if args.wait_for_gpu:
        wait_for_free_gpu(max_used_mib=3000, poll_sec=args.poll_sec)

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    # =========================================================================
    # STAGE 1: Domain 2 Spatial Transcriptomics — Adaptive Overlap-Gated VMD + Subspace
    # =========================================================================
    print("\n================ [1/3] Domain 2 ST: Adaptive Overlap-Gated VMD + Subspace ================", flush=True)
    st_cmd = [
        py, "-u", str(ROOT / "scripts" / "run_domain2_st_benchmark.py"),
        "--seeds", *[str(s) for s in args.st_seeds],
        "--only-configs", "gpm_plus_orth_lr", "adaptive_vmd_subspace_lr",
    ]
    subprocess.run(st_cmd, check=True)

    # =========================================================================
    # STAGE 2: Domain 1 Spatial Proteomics — Adaptive Overlap-Gated VMD + Save Unified Checkpoints
    # =========================================================================
    print("\n================ [2/3] Domain 1 Proteomics: Adaptive VMD+Subspace & Unified Checkpoints ================", flush=True)
    prot_json = out_dir / "v13_proteomics_adaptive.json"
    prot_res: dict[str, Any] = json.loads(prot_json.read_text()) if prot_json.exists() else {"methods": {}}

    base_kwargs = dict(
        shard_dir=Path(args.shard_dir),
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
        use_overlap_gated_vmd=False,
        use_svd_kd=False,
        use_full_kd=False,
        use_orth=False,
        use_jepa=False,
        use_xmodal_esm2=False,
        use_ewc=False,
        use_gpm=False,
        replay_ratio=0.0,
    )

    # 2a. Save clean Seed-42 checkpoint of our winning vmd_plus_orth_lr (if not already saved)
    vpo_ckpt_dir = out_dir / "checkpoints" / "vmd_plus_orth_lr_seed42"
    vpo_ckpt = vpo_ckpt_dir / "vmd_plus_orth_lr" / "final_checkpoint.pt"
    if not vpo_ckpt.exists():
        print("\n[RUN] Saving unified Seed-42 checkpoint for vmd_plus_orth_lr ...", flush=True)
        rep = run_continual_method(
            method_spec="vmd_plus_orth_lr",
            output_dir=vpo_ckpt_dir,
            seed=42,
            ablation_cfg={**base_off, "use_vmd": True, "use_orth": True, "save_checkpoint": True},
            **base_kwargs,
        )
        prot_res["vmd_plus_orth_seed42_ckpt_summary"] = rep["summary"]
        _save_json(prot_json, prot_res)
    else:
        print(f"[SKIP] Reusing existing checkpoint {vpo_ckpt}", flush=True)

    # 2b. Run adaptive_vmd_subspace_lr across all proteomics seeds (saving Seed-42 checkpoint!)
    prot_res["methods"].setdefault("adaptive_vmd_subspace_lr", {"per_seed": {}})
    adv_ckpt_dir = out_dir / "checkpoints" / "adaptive_vmd_subspace_lr_seed42"
    adv_ckpt = adv_ckpt_dir / "adaptive_vmd_subspace_lr" / "final_checkpoint.pt"

    for s in args.prot_seeds:
        sk = str(s)
        if sk in prot_res["methods"]["adaptive_vmd_subspace_lr"]["per_seed"] and (s != 42 or adv_ckpt.exists()):
            print(f"[SKIP] Proteomics/adaptive_vmd_subspace_lr seed={s}", flush=True)
            continue
        print(f"\n[RUN] Proteomics/adaptive_vmd_subspace_lr (seed={s}) ...", flush=True)
        save_flag = (s == 42)
        run_out = adv_ckpt_dir if save_flag else (out_dir / f"runs_seed_{s}")
        rep = run_continual_method(
            method_spec="adaptive_vmd_subspace_lr",
            output_dir=run_out,
            seed=s,
            ablation_cfg={**base_off, "use_overlap_gated_vmd": True, "use_orth": True, "save_checkpoint": save_flag},
            **base_kwargs,
        )
        summ = rep["summary"]
        prot_res["methods"]["adaptive_vmd_subspace_lr"]["per_seed"][sk] = summ
        rows = list(prot_res["methods"]["adaptive_vmd_subspace_lr"]["per_seed"].values())
        prot_res["methods"]["adaptive_vmd_subspace_lr"]["aggregate"] = {
            k: _agg(rows, k)
            for k in (
                "zs_skin_ct_f1", "zs_skin_imp_r", "seen_ct_f1_mean", "seen_imp_r_mean",
                "bwt_imp_r", "batch_integration", "scib_overall", "composite_score",
            )
        }
        _save_json(prot_json, prot_res)
        print(
            f"[DONE] Proteomics/adaptive_vmd_subspace_lr seed={s} | "
            f"CT={summ['zs_skin_ct_f1']:.3f} Imp={summ['zs_skin_imp_r']:.3f} "
            f"BWT={summ['bwt_imp_r']:+.3f} scIB={summ['scib_overall']:.3f} "
            f"Gates={summ.get('stage_gate_history', [])}",
            flush=True,
        )

    # =========================================================================
    # STAGE 3: Unified Downstream Evaluation on Sorin LUAD, METABRIC & MIBI-TOF
    # =========================================================================
    print("\n================ [3/3] Unified Downstream Eval (Sorin, METABRIC, MIBI-TOF) ================", flush=True)
    ckpt_args = [
        f"VMD_Plus_Orth={vpo_ckpt}",
        f"Adaptive_VMD_Subspace={adv_ckpt}",
    ]

    subprocess.run(
        [
            py, "-u", str(ROOT / "scripts" / "run_sorin_clinical_benchmark.py"),
            "--checkpoints", *ckpt_args,
            "--out-json", str(out_dir / "v13_sorin_unified.json"),
        ],
        check=True,
    )
    subprocess.run(
        [
            py, "-u", str(ROOT / "scripts" / "run_metabric_clinical_benchmark.py"),
            "--esm2-path", args.esm2_path,
            "--checkpoints", *ckpt_args,
            "--out-json", str(out_dir / "v13_metabric_unified.json"),
        ],
        check=True,
    )
    subprocess.run(
        [
            py, "-u", str(ROOT / "scripts" / "eval_mibitof_4th_platform.py"),
            "--esm2-path", args.esm2_path,
            "--checkpoints", *ckpt_args,
            "--out-json", str(out_dir / "v13_mibitof_unified.json"),
        ],
        check=True,
    )

    print(f"\n================ ALL v1.3 UNIFIED UPGRADES COMPLETE in {(time.perf_counter()-t0)/60:.1f} min ================", flush=True)


if __name__ == "__main__":
    main()
