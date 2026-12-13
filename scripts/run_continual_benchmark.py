#!/usr/bin/env python3
"""Run 4-stage Continual Low-Rank Knowledge Distillation benchmark across Pop!_OS cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.single_cell.continual import run_continual_method


def render_leaderboard(reports: list[dict[str, Any]]) -> str:
    ranked = sorted(reports, key=lambda r: r["summary"]["composite_score"], reverse=True)
    lines = [
        "# SpatialCL-KD Phase 2: Continual Spatial Proteomics Benchmark (Real ESM-2 + Zero-Replay Cross-Panel KD)",
        "",
        "| Rank | Method | Params (M) | VRAM (MB) | ZS Skin CT F1 | ZS Skin Imp r | Seen CT F1 | Seen Imp r | Breast Sub2 F1 | Brain Tx F1 | BWT Imp r | Batch Int | Composite |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, rep in enumerate(ranked, start=1):
        s = rep["summary"]
        bwt_str = "N/A (Oracle)" if s["base_method"] == "joint_oracle" else f"{s['bwt_imp_r']:+.3f}"
        lines.append(
            f"| {rank} | `{s['method']}` | {s['params_m']:.2f} | {s['peak_vram_mb']:.0f} | "
            f"{s['zs_skin_ct_f1']:.3f} | {s['zs_skin_imp_r']:.3f} | "
            f"{s['seen_ct_f1_mean']:.3f} | {s['seen_imp_r_mean']:.3f} | "
            f"{s['breast_subtype2_f1']:.3f} | {s['brain_treatment_f1']:.3f} | "
            f"{bwt_str} | {s['batch_integration']:.3f} | **{s['composite_score']:.4f}** |"
        )

    lines.extend(["", "## Zero-Shot Emergence Curve (`CODEX_human_Skin_ctcl_schuerch-16`)", ""])
    lines.append("| Method | Stage 1 (CycIF CRC) | Stage 2 (+CycIF Brain) | Stage 3 (+CODEX) | Stage 4 (+IMC) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for rep in ranked:
        s = rep["summary"]
        cells = []
        for st in rep["stages"]:
            zs = st.get("zero_shot_skin", {})
            cells.append(f"F1={zs.get('cell_type_f1', 0.0):.3f}, r={zs.get('imputation_r', 0.0):.3f}")
        while len(cells) < 4:
            cells.append("—")
        lines.append(f"| `{s['method']}` | " + " | ".join(cells[:4]) + " |")

    continual_only = [r for r in ranked if r["summary"]["base_method"] != "joint_oracle"]
    winner = continual_only[0]["summary"] if continual_only else ranked[0]["summary"]
    lines.extend(
        [
            "",
            f"**Continual Winner:** `{winner['method']}` "
            f"(Composite={winner['composite_score']:.4f}, "
            f"ZS Skin F1={winner['zs_skin_ct_f1']:.3f}, "
            f"ZS Skin Imp r={winner['zs_skin_imp_r']:.3f}, "
            f"BWT Imp r={winner['bwt_imp_r']:+.3f}, "
            f"Peak VRAM={winner['peak_vram_mb']:.0f} MB).",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-Stage Continual KD benchmark on Pop!_OS.")
    parser.add_argument(
        "--shard-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/shards",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/runs/continual_phase2",
    )
    parser.add_argument("--esm2-path", type=str, default=None)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "naive_ft",
            "ewc",
            "full_rank_kd",
            "cross_modal_esm2",
            "low_rank_kd:r16",
            "low_rank_kd:r32",
            "low_rank_kd:r64",
            "spatial_cl_kd:r32",
            "spatial_cl_kd:r64",
            "joint_oracle",
        ],
    )
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--kd-rank", type=int, default=32)
    parser.add_argument("--k-neighbors", type=int, default=24)
    parser.add_argument("--max-cells-per-cohort", type=int, default=16000)
    parser.add_argument("--max-eval-cells", type=int, default=2000)
    parser.add_argument("--epochs-per-stage", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reports: list[dict[str, Any]] = []
    for method_spec in args.methods:
        print(f"\n================ Running method: {method_spec} ================", flush=True)
        rep = run_continual_method(
            method_spec=method_spec,
            shard_dir=args.shard_dir,
            output_dir=out_dir,
            esm2_path=args.esm2_path,
            d_model=args.d_model,
            depth=args.depth,
            num_heads=args.num_heads,
            kd_rank=args.kd_rank,
            k_neighbors=args.k_neighbors,
            max_cells_per_cohort=args.max_cells_per_cohort,
            max_eval_cells=args.max_eval_cells,
            epochs_per_stage=args.epochs_per_stage,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        reports.append(rep)
        s = rep["summary"]
        print(
            f"Finished {s['method']} in {s['elapsed_sec']:.1f}s (VRAM={s['peak_vram_mb']:.0f}MB, "
            f"ESM2={s['esm2_loaded']}) | ZS_Skin_F1={s['zs_skin_ct_f1']:.3f} | "
            f"ZS_Imp_r={s['zs_skin_imp_r']:.3f} | Seen_F1={s['seen_ct_f1_mean']:.3f} | "
            f"BWT_Imp={s['bwt_imp_r']:+.3f} | Composite={s['composite_score']:.4f}",
            flush=True,
        )
        # Save incremental leaderboard after every method so progress is always visible
        lb = render_leaderboard(reports)
        (out_dir / "continual_leaderboard.md").write_text(lb, encoding="utf-8")
        with (out_dir / "all_continual_reports.json").open("w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)

    print("\n" + render_leaderboard(reports), flush=True)
    print(f"Saved leaderboard to {out_dir / 'continual_leaderboard.md'}", flush=True)


if __name__ == "__main__":
    main()
