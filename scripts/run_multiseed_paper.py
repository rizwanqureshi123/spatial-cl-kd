#!/usr/bin/env python3
"""Item 1: 3-Seed Paper-Ready Benchmark, Statistical Significance, LaTeX Table & Publication Figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.single_cell.continual import run_continual_method

METRICS = [
    ("zs_skin_ct_f1", "ZS Skin F1"),
    ("zs_skin_imp_r", "ZS Imp r"),
    ("seen_ct_f1_mean", "Seen CT F1"),
    ("seen_imp_r_mean", "Seen Imp r"),
    ("breast_subtype2_f1", "Breast Sub2 F1"),
    ("brain_treatment_f1", "Brain Tx F1"),
    ("bwt_imp_r", "BWT Imp r"),
    ("batch_integration", "Batch Int"),
    ("composite_score", "Composite"),
]


def aggregate_reports(all_runs: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    agg: list[dict[str, Any]] = []
    for method_spec, reps in all_runs.items():
        row: dict[str, Any] = {
            "method": reps[0]["summary"]["method"],
            "base_method": reps[0]["summary"]["base_method"],
            "params_m": float(np.mean([r["summary"]["params_m"] for r in reps])),
            "peak_vram_mb": float(np.mean([r["summary"]["peak_vram_mb"] for r in reps])),
            "n_seeds": len(reps),
        }
        for key, _ in METRICS:
            vals = [float(r["summary"][key]) for r in reps]
            row[f"{key}_mean"] = float(np.mean(vals))
            row[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{key}_vals"] = vals

        # Stage-by-stage Zero-Shot Emergence curve (mean ± std)
        n_stages = max(len(r["stages"]) for r in reps)
        zs_f1_curve, zs_imp_curve = [], []
        for s_idx in range(n_stages):
            f1s = [
                float(r["stages"][s_idx]["zero_shot_skin"].get("cell_type_f1", 0.0))
                for r in reps
                if s_idx < len(r["stages"])
            ]
            imps = [
                float(r["stages"][s_idx]["zero_shot_skin"].get("imputation_r", 0.0))
                for r in reps
                if s_idx < len(r["stages"])
            ]
            zs_f1_curve.append((float(np.mean(f1s)), float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0))
            zs_imp_curve.append((float(np.mean(imps)), float(np.std(imps, ddof=1)) if len(imps) > 1 else 0.0))
        row["zs_f1_curve"] = zs_f1_curve
        row["zs_imp_curve"] = zs_imp_curve
        agg.append(row)

    agg.sort(key=lambda r: r["composite_score_mean"], reverse=True)
    return agg


def render_markdown_and_latex(agg: list[dict[str, Any]], pvals: dict[str, float]) -> tuple[str, str]:
    md = [
        "# SpatialCL-KD: 3-Seed Pan-Cancer Continual Spatial Proteomics Results (Mean ± Std)",
        "",
        "| Method | Params (M) | ZS Skin F1 | ZS Imp r | Seen CT F1 | Breast Sub2 F1 | Brain Tx F1 | BWT Imp r | Batch Int | Composite |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in agg:
        bwt_s = (
            "N/A"
            if r["base_method"] == "joint_oracle"
            else f"{r['bwt_imp_r_mean']:+.3f} ± {r['bwt_imp_r_std']:.3f}"
        )
        md.append(
            f"| `{r['method']}` | {r['params_m']:.2f} | "
            f"{r['zs_skin_ct_f1_mean']:.3f} ± {r['zs_skin_ct_f1_std']:.3f} | "
            f"{r['zs_skin_imp_r_mean']:.3f} ± {r['zs_skin_imp_r_std']:.3f} | "
            f"{r['seen_ct_f1_mean_mean']:.3f} ± {r['seen_ct_f1_mean_std']:.3f} | "
            f"{r['breast_subtype2_f1_mean']:.3f} ± {r['breast_subtype2_f1_std']:.3f} | "
            f"{r['brain_treatment_f1_mean']:.3f} ± {r['brain_treatment_f1_std']:.3f} | "
            f"{bwt_s} | "
            f"{r['batch_integration_mean']:.3f} ± {r['batch_integration_std']:.3f} | "
            f"**{r['composite_score_mean']:.4f} ± {r['composite_score_std']:.4f}** |"
        )

    if pvals:
        md.extend(["", "## Paired t-Test Significance (`spatial_cl_kd_r32` vs. Baselines on Composite Score)", ""])
        for comp_name, pv in pvals.items():
            md.append(f"- vs. `{comp_name}`: **p = {pv:.4e}**")

    # Compact publication-ready LaTeX table
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{3-Seed Continual Spatial Proteomics Benchmark across 7 Pan-Cancer Cohorts (Mean $\pm$ Std).}",
        r"\label{tab:spatial_cl_kd_3seed}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Method & Params (M) & ZS Skin F1 & ZS Imp $r$ & Seen CT F1 & Breast Sub2 F1 & Brain Tx F1 & BWT Imp $r$ & Batch Int & Composite \\",
        r"\midrule",
    ]
    for r in agg:
        name = r["method"].replace("_", r"\_")
        bwt_s = "--" if r["base_method"] == "joint_oracle" else f"${r['bwt_imp_r_mean']:+.3f} \\pm {r['bwt_imp_r_std']:.3f}$"
        tex.append(
            f"{name} & {r['params_m']:.2f} & "
            f"${r['zs_skin_ct_f1_mean']:.3f} \\pm {r['zs_skin_ct_f1_std']:.3f}$ & "
            f"${r['zs_skin_imp_r_mean']:.3f} \\pm {r['zs_skin_imp_r_std']:.3f}$ & "
            f"${r['seen_ct_f1_mean_mean']:.3f} \\pm {r['seen_ct_f1_mean_std']:.3f}$ & "
            f"${r['breast_subtype2_f1_mean']:.3f} \\pm {r['breast_subtype2_f1_std']:.3f}$ & "
            f"${r['brain_treatment_f1_mean']:.3f} \\pm {r['brain_treatment_f1_std']:.3f}$ & "
            f"{bwt_s} & "
            f"${r['batch_integration_mean']:.3f} \\pm {r['batch_integration_std']:.3f}$ & "
            f"$\\mathbf{{{r['composite_score_mean']:.4f} \\pm {r['composite_score_std']:.4f}}}$ \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


def generate_figures(agg: list[dict[str, Any]], fig_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figure generation.")
        return

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Multi-Metric 3-Seed Ablation Bar Chart
    order = [r for r in agg if r["base_method"] != "joint_oracle"] + [
        r for r in agg if r["base_method"] == "joint_oracle"
    ]
    labels = [r["method"] for r in order]
    x = np.arange(len(labels))
    width = 0.20

    fig, ax = plt.subplots(figsize=(11, 5))
    plot_metrics = [
        ("zs_skin_ct_f1", "ZS Skin CT F1", "#2563EB"),
        ("seen_ct_f1_mean", "Seen CT F1", "#059669"),
        ("zs_skin_imp_r", "ZS Imputation r", "#D97706"),
        ("batch_integration", "Batch Integration", "#7C3AED"),
    ]
    for i, (mkey, mlabel, color) in enumerate(plot_metrics):
        means = [r[f"{mkey}_mean"] for r in order]
        stds = [r[f"{mkey}_std"] for r in order]
        ax.bar(x + (i - 1.5) * width, means, width, yerr=stds, capsize=3, label=mlabel, color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Score (Mean ± Std across 3 seeds)")
    ax.set_title("SpatialCL-KD vs. Continual Baselines & Joint Oracle (7 Pan-Cancer Cohorts)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_multiseed_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: 4-Stage Zero-Shot Emergence Curves (Cell Typing F1 & Imputation r)
    stage_labels = ["S1: CycIF CRC", "S2: +CycIF Brain", "S3: +CODEX", "S4: +IMC"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    palette = ["#2563EB", "#059669", "#D97706", "#DC2626", "#7C3AED", "#6B7280"]
    continual_rows = [r for r in agg if r["base_method"] != "joint_oracle"]
    for idx, r in enumerate(continual_rows):
        color = palette[idx % len(palette)]
        lw = 2.8 if "spatial_cl_kd" in r["method"] else 1.7
        xs = np.arange(len(r["zs_f1_curve"]))
        f1_m = np.array([v[0] for v in r["zs_f1_curve"]])
        f1_s = np.array([v[1] for v in r["zs_f1_curve"]])
        imp_m = np.array([v[0] for v in r["zs_imp_curve"]])
        imp_s = np.array([v[1] for v in r["zs_imp_curve"]])

        axes[0].plot(xs, f1_m, marker="o", linewidth=lw, label=r["method"], color=color)
        axes[0].fill_between(xs, f1_m - f1_s, f1_m + f1_s, alpha=0.14, color=color)
        axes[1].plot(xs, imp_m, marker="s", linewidth=lw, label=r["method"], color=color)
        axes[1].fill_between(xs, imp_m - imp_s, imp_m + imp_s, alpha=0.14, color=color)

    for ax, title, ylabel in [
        (axes[0], "Zero-Shot Cell Typing (Untouched CODEX Skin CTCL)", "Macro-F1"),
        (axes[1], "Zero-Shot Whole-Channel Imputation (Untouched CODEX Skin)", "Pearson r"),
    ]:
        ax.set_xticks(np.arange(len(stage_labels)))
        ax.set_xticklabels(stage_labels, rotation=15, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_zeroshot_emergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Stability (Anti-Forgetting BWT) vs. Plasticity (ZS Skin F1) Pareto Frontier
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for idx, r in enumerate(continual_rows):
        color = palette[idx % len(palette)]
        x_val = r["bwt_imp_r_mean"]
        y_val = r["zs_skin_ct_f1_mean"]
        ax.errorbar(
            x_val,
            y_val,
            xerr=r["bwt_imp_r_std"],
            yerr=r["zs_skin_ct_f1_std"],
            fmt="o",
            markersize=10 if "spatial_cl_kd" in r["method"] else 7,
            capsize=4,
            color=color,
            label=f"{r['method']} ({r['params_m']:.2f}M)",
        )
        ax.annotate(r["method"], (x_val, y_val), textcoords="offset points", xytext=(7, 5), fontsize=9)
    ax.set_xlabel("Stability: Backward Transfer on Imputation r (Closer to 0 = Less Forgetting)")
    ax.set_ylabel("Zero-Shot Generalization: Unseen CODEX Skin Macro-F1")
    ax.set_title("Stability–Generalization Pareto Frontier (3 Seeds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_stability_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3 publication figures to {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-seed paper benchmark + scaled SpatialCL-KD-Base.")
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
        default="/home/rizwanqureshi12/foundation_model/runs/paper_3seed",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["naive_ft", "ewc", "full_rank_kd", "low_rank_kd:r32", "spatial_cl_kd:r32", "joint_oracle"],
    )
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--k-neighbors", type=int, default=24)
    parser.add_argument("--max-cells-per-cohort", type=int, default=16000)
    parser.add_argument("--max-eval-cells", type=int, default=2000)
    parser.add_argument("--epochs-per-stage", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--run-scaled-base", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in args.methods}
    for seed in args.seeds:
        seed_dir = out_dir / f"seed_{seed}"
        for method_spec in args.methods:
            # Resume cleanly if a seed+method already finished!
            run_name = method_spec.replace(":", "_")
            cached_rep = seed_dir / run_name / "report.json"
            if cached_rep.exists():
                print(f"[RESUME] Loading cached {method_spec} seed={seed}", flush=True)
                rep = json.loads(cached_rep.read_text(encoding="utf-8"))
            else:
                print(f"\n=== [Seed {seed}] Running {method_spec} ===", flush=True)
                rep = run_continual_method(
                    method_spec=method_spec,
                    shard_dir=args.shard_dir,
                    output_dir=seed_dir,
                    esm2_path=args.esm2_path,
                    d_model=args.d_model,
                    depth=args.depth,
                    num_heads=args.num_heads,
                    k_neighbors=args.k_neighbors,
                    max_cells_per_cohort=args.max_cells_per_cohort,
                    max_eval_cells=args.max_eval_cells,
                    epochs_per_stage=args.epochs_per_stage,
                    batch_size=args.batch_size,
                    seed=seed,
                )
            all_runs[method_spec].append(rep)

        # Write incremental summary after each seed
        completed = {k: v for k, v in all_runs.items() if v}
        agg = aggregate_reports(completed)
        pvals: dict[str, float] = {}
        ours = next((r for r in agg if r["method"] == "spatial_cl_kd_r32"), None)
        if ours is not None and len(ours["composite_score_vals"]) >= 2:
            for r in agg:
                if r["method"] != ours["method"] and len(r["composite_score_vals"]) == len(ours["composite_score_vals"]):
                    _, pv = stats.ttest_rel(ours["composite_score_vals"], r["composite_score_vals"])
                    if np.isfinite(pv):
                        pvals[r["method"]] = float(pv)

        md, tex = render_markdown_and_latex(agg, pvals)
        (out_dir / "paper_table_3seed.md").write_text(md, encoding="utf-8")
        (out_dir / "paper_table_3seed.tex").write_text(tex, encoding="utf-8")
        with (out_dir / "aggregated_3seed.json").open("w", encoding="utf-8") as f:
            json.dump({"aggregated": agg, "p_values": pvals}, f, indent=2)
        generate_figures(agg, out_dir / "figures")

    if args.run_scaled_base:
        print("\n=== Scaling final SpatialCL-KD-Base (d=384, depth=6, 35k cells/cohort) ===", flush=True)
        base_rep = run_continual_method(
            method_spec="spatial_cl_kd:r48",
            shard_dir=args.shard_dir,
            output_dir=out_dir / "scaled_base",
            esm2_path=args.esm2_path,
            d_model=384,
            depth=6,
            num_heads=8,
            k_neighbors=24,
            max_cells_per_cohort=35000,
            max_eval_cells=2500,
            epochs_per_stage=5,
            batch_size=96,
            lr=3e-4,
            seed=42,
        )
        print("Scaled SpatialCL-KD-Base summary:", json.dumps(base_rep["summary"], indent=2), flush=True)

    print("\nALL_PAPER_EXPERIMENTS_DONE", flush=True)


if __name__ == "__main__":
    main()
