#!/usr/bin/env python3
"""Compute exact scIB-reproducible composite scores, Welch t-tests, per-metric ranks,
and 1,000-draw Dirichlet weight-perturbation sensitivity on the 5-seed SpatialCL-KD benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/Users/rizwanai/.gemini/antigravity/scratch/spatial-kd-fm")
RDIR = ROOT / "paper" / "v1_results"


def scib_composite(d: dict) -> float:
    bwt = float(d.get("bwt_imp_r", 0.0))
    anti_f = max(0.0, 1.0 + 2.0 * min(0.0, bwt))
    seen_imp = float(d.get("seen_imp_r_mean", d.get("zs_skin_imp_r", 0.0)))
    return (
        0.25 * float(d["zs_skin_ct_f1"])
        + 0.20 * max(0.0, float(d["zs_skin_imp_r"]))
        + 0.20 * float(d["seen_ct_f1_mean"])
        + 0.15 * max(0.0, seen_imp)
        + 0.10 * float(d["scib_overall"])
        + 0.10 * anti_f
    )


def main() -> None:
    s1 = json.loads((RDIR / "sprint1_audit_summary.json").read_text())
    s2 = json.loads((RDIR / "sprint2_summary.json").read_text())
    a1 = s1["A1_factorial"]
    a2 = s1["A2_oracle_convergence"]
    adp_runs = s2["S2_adapter_cl"]["adapter_cl_lr"]["per_seed"]

    methods: dict[str, list[dict]] = {}
    for k in [
        "naive_ft_lr",
        "ewc_lr",
        "lwf_full_kd_lr",
        "gpm_lr",
        "vmd_only_lr",
        "svd_only_lr",
        "orth_only_lr",
        "vmd_plus_svd_lr",
        "vmd_plus_orth_lr",
        "full_no_jepa_lr",
        "full_spatial_cl_kd_lr",
        "full_spatial_cl_dense",
        "er_replay_5pct_lr",
    ]:
        methods[k] = list(a1[k]["per_seed"].values())
    methods["joint_oracle_12ep_lr"] = list(a2["joint_oracle_12ep_lr"]["per_seed"].values())
    methods["adapter_cl_lr"] = list(adp_runs.values())

    # 1. Exact scIB-based composite per method
    scib_comp_summary = {}
    for m, runs in methods.items():
        vals_scib = [scib_composite(r) for r in runs]
        vals_orig = [float(r["composite_score"]) for r in runs]
        scib_comp_summary[m] = {
            "n": len(runs),
            "scib_comp_mean": float(np.mean(vals_scib)),
            "scib_comp_std": float(np.std(vals_scib, ddof=1)) if len(vals_scib) > 1 else 0.0,
            "orig_comp_mean": float(np.mean(vals_orig)),
            "orig_comp_std": float(np.std(vals_orig, ddof=1)) if len(vals_orig) > 1 else 0.0,
            "batch_int_mean": float(np.mean([float(r.get("batch_integration", r["scib_overall"])) for r in runs])),
            "scib_mean": float(np.mean([float(r["scib_overall"]) for r in runs])),
            "per_seed_scib_comp": [round(v, 5) for v in vals_scib],
        }

    # 2. Welch t-tests vs vmd_plus_orth_lr
    welch = {}
    ref = methods["vmd_plus_orth_lr"]
    for cmp_name in ["naive_ft_lr", "ewc_lr", "lwf_full_kd_lr", "gpm_lr", "adapter_cl_lr", "er_replay_5pct_lr", "vmd_only_lr", "orth_only_lr"]:
        other = methods[cmp_name]
        welch[cmp_name] = {}
        for metric in ["orig_comp", "scib_comp", "zs_skin_ct_f1", "zs_skin_imp_r", "bwt_imp_r", "scib_overall"]:
            if metric == "orig_comp":
                v1 = [float(r["composite_score"]) for r in ref]
                v2 = [float(r["composite_score"]) for r in other]
            elif metric == "scib_comp":
                v1 = [scib_composite(r) for r in ref]
                v2 = [scib_composite(r) for r in other]
            else:
                v1 = [float(r[metric]) for r in ref]
                v2 = [float(r[metric]) for r in other]
            t_stat, p_val = stats.ttest_ind(v1, v2, equal_var=False)
            welch[cmp_name][metric] = {
                "diff": round(float(np.mean(v1) - np.mean(v2)), 4),
                "t": round(float(t_stat), 3),
                "p": float(p_val),
            }

    # 3. 1,000-draw Dirichlet(1,...,1) weight-perturbation sensitivity across zero-replay continual methods
    zero_replay_methods = [
        "naive_ft_lr",
        "ewc_lr",
        "lwf_full_kd_lr",
        "gpm_lr",
        "vmd_only_lr",
        "svd_only_lr",
        "orth_only_lr",
        "vmd_plus_svd_lr",
        "vmd_plus_orth_lr",
        "full_no_jepa_lr",
        "full_spatial_cl_kd_lr",
        "full_spatial_cl_dense",
    ]
    metric_names = ["zs_skin_ct_f1", "zs_skin_imp_r", "seen_ct_f1_mean", "seen_imp_r_mean", "scib_overall", "anti_forget"]
    mat = np.zeros((len(zero_replay_methods), len(metric_names)), dtype=np.float64)
    for i, m in enumerate(zero_replay_methods):
        runs = methods[m]
        mat[i, 0] = np.mean([float(r["zs_skin_ct_f1"]) for r in runs])
        mat[i, 1] = np.mean([max(0.0, float(r["zs_skin_imp_r"])) for r in runs])
        mat[i, 2] = np.mean([float(r["seen_ct_f1_mean"]) for r in runs])
        mat[i, 3] = np.mean([max(0.0, float(r["seen_imp_r_mean"])) for r in runs])
        mat[i, 4] = np.mean([float(r["scib_overall"]) for r in runs])
        mat[i, 5] = np.mean([max(0.0, 1.0 + 2.0 * min(0.0, float(r["bwt_imp_r"]))) for r in runs])

    rng = np.random.default_rng(42)
    W = rng.dirichlet(np.ones(len(metric_names)), size=1000)  # [1000, 6]
    scores_all = mat @ W.T  # [M, 1000]
    # Rank 1 = best
    order = np.argsort(-scores_all, axis=0)
    ranks = np.empty_like(order)
    for j in range(1000):
        ranks[order[:, j], j] = np.arange(1, len(zero_replay_methods) + 1)

    # Also compute exact per-metric ranks (1 = best)
    per_metric_ranks = {}
    for mi, mname in enumerate(metric_names):
        r_idx = np.argsort(-mat[:, mi])
        rk = np.empty(len(zero_replay_methods), dtype=int)
        rk[r_idx] = np.arange(1, len(zero_replay_methods) + 1)
        per_metric_ranks[mname] = {zero_replay_methods[i]: int(rk[i]) for i in range(len(zero_replay_methods))}

    dirichlet_summary = {}
    for i, m in enumerate(zero_replay_methods):
        dirichlet_summary[m] = {
            "top1_pct": round(float(np.mean(ranks[i] == 1) * 100.0), 1),
            "top2_pct": round(float(np.mean(ranks[i] <= 2) * 100.0), 1),
            "top3_pct": round(float(np.mean(ranks[i] <= 3) * 100.0), 1),
            "mean_dirichlet_rank": round(float(np.mean(ranks[i])), 2),
            "mean_per_metric_rank": round(float(np.mean([per_metric_ranks[mn][m] for mn in metric_names])), 2),
            "per_metric_ranks": {mn: per_metric_ranks[mn][m] for mn in metric_names},
        }

    # Also check how often VMD+Orth or VMD+SVD+Orth beats Naive FT, EWC, LwF, GPM under Dirichlet weights
    idx_vo = zero_replay_methods.index("vmd_plus_orth_lr")
    pairwise_win_pct = {}
    for base in ["naive_ft_lr", "ewc_lr", "lwf_full_kd_lr", "gpm_lr", "vmd_only_lr", "orth_only_lr", "svd_only_lr"]:
        ib = zero_replay_methods.index(base)
        pairwise_win_pct[base] = round(float(np.mean(scores_all[idx_vo] > scores_all[ib]) * 100.0), 1)

    # Additivity math check
    def _m(name, key):
        return float(np.mean([float(r[key]) for r in methods[name]]))

    additivity = {}
    for key in ["zs_skin_ct_f1", "zs_skin_imp_r", "seen_ct_f1_mean", "bwt_imp_r"]:
        ft = _m("naive_ft_lr", key)
        vmd = _m("vmd_only_lr", key)
        orth = _m("orth_only_lr", key)
        both = _m("vmd_plus_orth_lr", key)
        expected_add = ft + (vmd - ft) + (orth - ft)
        additivity[key] = {
            "ft": round(ft, 4),
            "vmd": round(vmd, 4),
            "orth": round(orth, 4),
            "expected_additive": round(expected_add, 4),
            "observed_vmd_plus_orth": round(both, 4),
            "interaction_delta": round(both - expected_add, 4),
        }
    ft_c = scib_comp_summary["naive_ft_lr"]["scib_comp_mean"]
    v_c = scib_comp_summary["vmd_only_lr"]["scib_comp_mean"]
    o_c = scib_comp_summary["orth_only_lr"]["scib_comp_mean"]
    b_c = scib_comp_summary["vmd_plus_orth_lr"]["scib_comp_mean"]
    additivity["scib_composite"] = {
        "ft": round(ft_c, 4),
        "vmd": round(v_c, 4),
        "orth": round(o_c, 4),
        "expected_additive": round(ft_c + (v_c - ft_c) + (o_c - ft_c), 4),
        "observed_vmd_plus_orth": round(b_c, 4),
        "interaction_delta": round(b_c - (ft_c + (v_c - ft_c) + (o_c - ft_c)), 4),
    }

    out = {
        "scib_composite_summary": scib_comp_summary,
        "welch_vs_vmd_plus_orth": welch,
        "dirichlet_1000_zero_replay": dirichlet_summary,
        "vmd_plus_orth_pairwise_win_pct_dirichlet": pairwise_win_pct,
        "additivity_check": additivity,
    }
    out_path = RDIR / "v12_sensitivity_stats.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== EXACT scIB-COMPOSITE vs ORIGINAL COMPOSITE ===")
    for m, v in scib_comp_summary.items():
        print(f"{m:24s} (n={v['n']}) | scIB-Comp={v['scib_comp_mean']:.4f}±{v['scib_comp_std']:.4f} | Orig-Comp={v['orig_comp_mean']:.4f}±{v['orig_comp_std']:.4f} | BatchInt={v['batch_int_mean']:.3f} | scIB={v['scib_mean']:.3f}")

    print("\n=== DIRICHLET 1,000-WEIGHT SENSITIVITY (ZERO-REPLAY METHODS) ===")
    for m, v in sorted(dirichlet_summary.items(), key=lambda x: x[1]["mean_dirichlet_rank"]):
        print(f"{m:24s} | MeanRank={v['mean_dirichlet_rank']:4.2f} | Top1={v['top1_pct']:5.1f}% | Top3={v['top3_pct']:5.1f}% | MeanMetricRank={v['mean_per_metric_rank']:4.2f}")

    print("\n=== VMD+ORTH PAIRWISE WIN% OVER ZERO-REPLAY BASELINES (1000 DIRICHLET WEIGHTS) ===")
    print(pairwise_win_pct)

    print("\n=== WELCH p-VALUES (VMD+Orth vs 5% Replay) ===")
    print(json.dumps(welch["er_replay_5pct_lr"], indent=2))

    print("\n=== ADDITIVITY CHECK ===")
    print(json.dumps(additivity, indent=2))


if __name__ == "__main__":
    main()
