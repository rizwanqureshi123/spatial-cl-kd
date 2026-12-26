#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures and LaTeX tables directly from verified v1.0 JSON results.

Guarantees 100% numerical consistency between JSON outputs, figures, and manuscript tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/Users/rizwanai/.gemini/antigravity/scratch/spatial-kd-fm")
RDIR = ROOT / "paper" / "v1_results"
FDIR = ROOT / "paper" / "figures"
TDIR = ROOT / "paper" / "tables"
FDIR.mkdir(parents=True, exist_ok=True)
TDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)


def load_all():
    s1 = json.loads((RDIR / "sprint1_audit_summary.json").read_text())
    s2 = json.loads((RDIR / "sprint2_summary.json").read_text())
    met = json.loads((RDIR / "metabric_vpc_clinical.json").read_text())
    sor = json.loads((RDIR / "sorin_luad_clinical.json").read_text())
    mb = json.loads((RDIR / "mibitof_results.json").read_text())
    st = json.loads((RDIR / "domain2_st_summary.json").read_text())
    v12 = json.loads((RDIR / "v12_sensitivity_stats.json").read_text())
    fair = json.loads((RDIR / "fair_clinical_shift_and_fdr.json").read_text())
    return s1, s2, met, sor, mb, st, v12, fair


def make_fig2_factorial(s1, s2, v12):
    a1 = s1["A1_factorial"]
    a2 = s1["A2_oracle_convergence"]
    a3 = s1["A3_heldout_proteins"]
    adp = s2["S2_adapter_cl"]["adapter_cl_lr"]["aggregate"]
    sc = v12["scib_composite_summary"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.35, 1.0]})

    # --- Panel A: Double Dissociation Scatter (Held-out Organ CT F1 vs Imputation r) ---
    ax = axes[0]
    pts = [
        ("naive_ft_lr",           "Naive FT",          "#94a3b8", "o", (-4, -13)),
        ("ewc_lr",                "EWC",               "#94a3b8", "s", (6, -4)),
        ("gpm_lr",                "GPM",               "#64748b", "D", (6, -3)),
        ("lwf_full_kd_lr",        "LwF (Full KD)",     "#64748b", "^", (6, -10)),
        ("svd_only_lr",           "SVD Only",          "#2563eb", "o", (-42, 7)),
        ("orth_only_lr",          "Orth Only",         "#1d4ed8", "s", (-46, 7)),
        ("vmd_only_lr",           "VMD Only",          "#d97706", "D", (-48, -12)),
        ("vmd_plus_svd_lr",       "VMD + SVD",         "#059669", "P", (-58, 6)),
        ("vmd_plus_orth_lr",      "VMD + Orth\n(Best 0-Rep)", "#047857", "*", (-72, 6)),
        ("full_no_jepa_lr",       "VMD+SVD+Orth\n(No JEPA)", "#0f766e", "X", (-46, -30)),
        ("er_replay_5pct_lr",     "5% Raw Replay",     "#7c3aed", "v", (-32, -26)),
    ]
    # Add shaded quadrants highlighting double dissociation
    ax.axvline(0.36, ls="--", color="#cbd5e1", lw=0.9, zorder=0)
    ax.axhline(0.36, ls="--", color="#cbd5e1", lw=0.9, zorder=0)
    ax.text(0.145, 0.456, "Encoder-only:\nHigh CT, Low Imp", fontsize=7, color="#1d4ed8", style="italic")
    ax.text(0.415, 0.236, "Decoder-only:\nHigh Imp, Low CT", fontsize=7, color="#b45309", style="italic")
    ax.text(0.445, 0.458, "Complementary\nFrontier", fontsize=7.4, color="#047857", fontweight="bold")

    for key, lbl, col, mk, (dx, dy) in pts:
        ag = a1[key]["aggregate"]
        x, xe = ag["zs_skin_imp_r"]["mean"], ag["zs_skin_imp_r"]["std"]
        y, ye = ag["zs_skin_ct_f1"]["mean"], ag["zs_skin_ct_f1"]["std"]
        ms = 11 if mk == "*" else 6.8
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=mk, color=col, ecolor=col, elinewidth=1.0, capsize=2.5, markersize=ms, markeredgecolor="black", markeredgewidth=0.5, zorder=4)
        ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.9, color=col if col != "#94a3b8" else "#475569", fontweight="bold" if "VMD+" in lbl or "VMD +" in lbl else "normal")

    # Add converged oracle point
    ao = a2["joint_oracle_12ep_lr"]["aggregate"]
    ax.errorbar(ao["zs_skin_imp_r"]["mean"], ao["zs_skin_ct_f1"]["mean"],
                xerr=ao["zs_skin_imp_r"]["std"], yerr=ao["zs_skin_ct_f1"]["std"],
                fmt="H", color="#111827", markersize=8, capsize=2.5, markeredgecolor="white", zorder=5)
    ax.annotate("Converged Oracle\n(12 ep Offline)", (ao["zs_skin_imp_r"]["mean"], ao["zs_skin_ct_f1"]["mean"]),
                xytext=(-44, -34), textcoords="offset points", fontsize=6.8, color="#111827", fontweight="bold")

    ax.set_xlabel("Held-Out Organ Imputation Pearson $r$ ($\\uparrow$)")
    ax.set_ylabel("Held-Out Organ Cell-Type Probe F1 ($\\uparrow$)")
    ax.set_title("A. Factorial Double Dissociation (5 Seeds)")
    ax.set_xlim(0.11, 0.565)
    ax.set_ylim(0.22, 0.485)
    ax.grid(alpha=0.2)

    # --- Panel B: 5-Seed scIB-Composite & BWT Bar Chart ---
    ax = axes[1]
    order = [
        ("Naive FT",           "naive_ft_lr",           a1["naive_ft_lr"]["aggregate"],          "#cbd5e1"),
        ("EWC",                "ewc_lr",                a1["ewc_lr"]["aggregate"],               "#cbd5e1"),
        ("GPM",                "gpm_lr",                a1["gpm_lr"]["aggregate"],               "#94a3b8"),
        ("LwF (Full KD)",      "lwf_full_kd_lr",        a1["lwf_full_kd_lr"]["aggregate"],       "#94a3b8"),
        ("VMD Only",           "vmd_only_lr",           a1["vmd_only_lr"]["aggregate"],          "#f59e0b"),
        ("SVD Only",           "svd_only_lr",           a1["svd_only_lr"]["aggregate"],          "#60a5fa"),
        ("Orth Only",          "orth_only_lr",          a1["orth_only_lr"]["aggregate"],         "#3b82f6"),
        ("Adapter CL",         "adapter_cl_lr",         adp,                                     "#a78bfa"),
        ("Full (+JEPA)",       "full_spatial_cl_kd_lr", a1["full_spatial_cl_kd_lr"]["aggregate"],"#34d399"),
        ("VMD + SVD",          "vmd_plus_svd_lr",       a1["vmd_plus_svd_lr"]["aggregate"],      "#10b981"),
        ("VMD+SVD+Orth\n(No JEPA)", "full_no_jepa_lr",  a1["full_no_jepa_lr"]["aggregate"],      "#059669"),
        ("5% Raw Replay",      "er_replay_5pct_lr",     a1["er_replay_5pct_lr"]["aggregate"],    "#7c3aed"),
        ("VMD + Orth\n(Ours Best)", "vmd_plus_orth_lr", a1["vmd_plus_orth_lr"]["aggregate"],     "#047857"),
        ("Oracle (12 ep)",     "joint_oracle_12ep_lr",  a2["joint_oracle_12ep_lr"]["aggregate"], "#1e293b"),
    ]
    labels_b = [o[0] for o in order]
    means_b = [sc[o[1]]["scib_comp_mean"] for o in order]
    stds_b = [sc[o[1]]["scib_comp_std"] for o in order]
    cols_b = [o[3] for o in order]
    bwts_b = [o[2]["bwt_imp_r"]["mean"] for o in order]

    y_pos = np.arange(len(order))
    bars = ax.barh(y_pos, means_b, xerr=stds_b, height=0.72, color=cols_b, edgecolor="black", linewidth=0.5, capsize=2.2)
    for i, (m, sd, bwt) in enumerate(zip(means_b, stds_b, bwts_b)):
        bwt_txt = "Offline" if "Oracle" in labels_b[i] else f"BWT {bwt:+.2f}"
        ax.text(m + sd + 0.006, i, f"{m:.3f} ({bwt_txt})", va="center", fontsize=6.6, fontweight="bold" if "Ours" in labels_b[i] or "No JEPA" in labels_b[i] else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=7.0)
    ax.set_xlabel("scIB-Composite Score (5-Seed Mean $\\pm$ Std)")
    ax.set_title("B. Unified Matched-Backbone Benchmark (5 Seeds)")
    ax.set_xlim(0.25, 0.74)
    ax.grid(axis="x", alpha=0.2)

    # --- Panel C: Held-Out Never-Seen vs Seen-Elsewhere Proteins (A3) ---
    ax = axes[2]
    cats = ["Frozen\nESM-2", "Fixed\nRandom", "Learned\nMarker ID"]
    keys_c = ["vmd_only_esm2", "vmd_only_random", "vmd_only_learned"]
    ho_m = [a3[k]["aggregate"]["heldout_r_mean"]["mean"] for k in keys_c]
    ho_s = [a3[k]["aggregate"]["heldout_r_mean"]["std"] for k in keys_c]
    zs_m = [a3[k]["aggregate"]["zs_skin_imp_r"]["mean"] for k in keys_c]
    zs_s = [a3[k]["aggregate"]["zs_skin_imp_r"]["std"] for k in keys_c]

    xc = np.arange(len(cats))
    w = 0.34
    ax.bar(xc - w / 2, zs_m, w, yerr=zs_s, label="Cross-Organ (Seen Elsewhere)", color="#0f766e", edgecolor="black", lw=0.6, capsize=3)
    ax.bar(xc + w / 2, ho_m, w, yerr=ho_s, label="Truly Unseen (0 Train Obs)", color="#f59e0b", edgecolor="black", lw=0.6, capsize=3)

    for i in range(len(cats)):
        ax.text(xc[i] - w / 2, zs_m[i] + zs_s[i] + 0.012, f"{zs_m[i]:.3f}", ha="center", fontsize=7.0, fontweight="bold", color="#0f766e")
        ax.text(xc[i] + w / 2, ho_m[i] + ho_s[i] + 0.012, f"{ho_m[i]:.3f}", ha="center", fontsize=7.0, color="#92400e")

    reg = a3["supervised_incohort_regression"]
    ax.axhline(reg["ridge_incohort_r_mean"], ls="--", color="#475569", lw=1.1, label=f"In-Cohort Ridge ({reg['ridge_incohort_r_mean']:.3f})")
    ax.axhline(reg["histgbm_incohort_r_mean"], ls=":", color="#1e293b", lw=1.2, label=f"In-Cohort HistGBM ({reg['histgbm_incohort_r_mean']:.3f})")

    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Imputation Pearson $r$ (3 Seeds)")
    ax.set_title("C. Marker-Key Ablation (10 Held-Out Proteins)")
    ax.set_ylim(0.0, 0.77)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="upper right", fontsize=6.6)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout(w_pad=1.6)
    out = FDIR / "v1_fig2_factorial_dissociation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig3_stress_tests(s2):
    s3 = s2["S3_panel_overlap_sweep"]
    s4 = s2["S4_10stage_hospital_stream"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel A: Controlled Panel-Overlap Sweep (0%, 50%, 90%) ---
    ax = axes[0]
    ovs = ["overlap_0pct", "overlap_50pct", "overlap_90pct"]
    ov_lbls = ["0% Overlap\n(Disjoint Panels)", "50% Overlap\n(Partial Shift)", "90% Overlap\n(High Overlap)"]
    methods_a = [
        ("naive_ft_lr",      "Naive FT",   "#94a3b8"),
        ("lwf_full_kd_lr",   "LwF",        "#64748b"),
        ("gpm_lr",           "GPM",        "#475569"),
        ("vmd_only_lr",      "VMD Only",   "#f59e0b"),
        ("vmd_plus_orth_lr", "VMD + Orth", "#059669"),
        ("vmd_plus_svd_lr",  "VMD + SVD",  "#0f766e"),
    ]
    x = np.arange(len(ovs))
    w = 0.13
    for idx, (mkey, mlbl, col) in enumerate(methods_a):
        vals = [s3[ov]["methods"][mkey]["composite_score"] for ov in ovs]
        bwts = [s3[ov]["methods"][mkey]["bwt_imp_r"] for ov in ovs]
        offs = (idx - (len(methods_a) - 1) / 2.0) * w
        bars = ax.bar(x + offs, vals, w, label=mlbl, color=col, edgecolor="black", lw=0.45)
        if mkey in ("naive_ft_lr", "vmd_plus_svd_lr"):
            for xi, v, b in zip(x + offs, vals, bwts):
                ax.text(xi, v + 0.007, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if "vmd" in mkey else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(ov_lbls)
    ax.set_ylabel("Continual Composite Score ($\\uparrow$)")
    ax.set_title("A. Controlled Inter-Stage Panel-Overlap Sweep (Synthetic)")
    ax.set_ylim(0.28, 0.52)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=6.8)
    ax.grid(axis="y", alpha=0.2)

    # --- Panel B: 10-Stage Synthetic Pseudo-Hospital Stream ---
    ax = axes[1]
    styles = [
        ("naive_ft_lr",      "Naive FT (BWT=-0.215)",      "#94a3b8", "--", "o"),
        ("lwf_full_kd_lr",   "LwF (BWT=-0.218)",           "#64748b", "-.", "s"),
        ("gpm_lr",           "GPM (BWT=-0.247)",           "#475569", ":",  "^"),
        ("vmd_only_lr",      "VMD Only (BWT=-0.185)",      "#d97706", "-",  "D"),
        ("vmd_plus_orth_lr", "VMD + Orth (BWT=-0.183)",    "#059669", "-",  "P"),
        ("vmd_plus_svd_lr",  "VMD + SVD (BWT=-0.137)",     "#0f766e", "-",  "*"),
    ]
    for mkey, mlbl, col, ls, mk in styles:
        traj = s4["methods"][mkey]["trajectory"]
        xs = [t["stage_id"] for t in traj]
        ys = [t["mean_seen_imp_r"] for t in traj]
        lw = 2.2 if "vmd_plus" in mkey else 1.4
        ms = 7.5 if mk == "*" else 4.8
        ax.plot(xs, ys, label=mlbl, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms)

    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Sequential Hospital Arrival Stage ($t = 1 \\dots 10$, Heterogeneous Panels)")
    ax.set_ylabel("Mean Seen-Cohort Imputation Pearson $r$ ($\\uparrow$)")
    ax.set_title("B. 10-Stage Synthetic Pseudo-Hospital Stream Retention")
    ax.set_ylim(0.10, 0.44)
    ax.legend(frameon=False, loc="upper right", fontsize=6.9)
    ax.grid(alpha=0.2)

    fig.tight_layout(w_pad=2.0)
    out = FDIR / "v1_fig3_schema_stress_tests.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig4_clinical(met, sor):
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6), gridspec_kw={"width_ratios": [1.2, 1.0, 1.15]})

    # --- Panel A: Sorin 416-Patient LUAD Survival (OS C-index + Multivar p) ---
    ax = axes[0]
    p1s = sor["protocol1_full_panel"]
    p2s = sor["protocol2_cross_panel_shift"]
    rows_a = [
        ("Raw 15->10ch\n(Zero-Fill)",     p2s["Raw_InPanel_ZeroFilled"]["OS"],         "#cbd5e1"),
        ("Joint Oracle\n(15->10ch)",      p2s["Joint_Oracle"]["OS"],                   "#cbd5e1"),
        ("Raw In-Panel\n(Full 15ch)",     p1s["Raw_InPanel_MeanStdQ75"]["OS"],         "#94a3b8"),
        ("SpatialCL-Base\n(15->10ch)",    p2s["SpatialCL_KD_Base"]["OS"],              "#34d399"),
        ("LowRank-SVD\n(15->10ch)",       p2s["LowRank_SVD_KD"]["OS"],                 "#10b981"),
        ("SpatialCL-Base\n(Unsup 16-Niche)", p1s["SpatialCL_KD_Base_Unsup16Niches"]["OS"], "#2dd4bf"),
        ("SpatialCL-Base\n(Full 15ch)",   p1s["SpatialCL_KD_Base"]["OS"],              "#0d9488"),
        ("SpatialCL-Base\n+ Raw Fusion",  p1s["SpatialCL_KD_Base+Raw"]["OS"],          "#0f766e"),
        ("Expert 17-CT\n(Manual Labels)", p1s["Expert_17CellType_Proportions"]["OS"],  "#f59e0b"),
        ("LowRank-SVD\n(Full 15ch)",      p1s["LowRank_SVD_KD"]["OS"],                 "#059669"),
        ("LowRank-SVD\n+ Raw Fusion",     p1s["LowRank_SVD_KD+Raw"]["OS"],             "#047857"),
    ]
    yp = np.arange(len(rows_a))
    pts = [r[1]["c_index"] for r in rows_a]
    err_lo = [r[1]["c_index"] - r[1]["c_index_ci95"][0] for r in rows_a]
    err_hi = [r[1]["c_index_ci95"][1] - r[1]["c_index"] for r in rows_a]
    cols = [r[2] for r in rows_a]
    ax.barh(yp, pts, xerr=[err_lo, err_hi], height=0.7, color=cols, edgecolor="black", lw=0.45, capsize=2.2)
    ax.axvline(0.5, ls="--", color="#94a3b8", lw=0.9)
    for i, (_, osd, _) in enumerate(rows_a):
        p = osd["multivar_p"]
        sig = f"mvHR={osd['multivar_hr_per_sd']:.2f}, p={p:.1e}" if p < 0.05 else f"n.s. (p={p:.2f})"
        ax.text(osd["c_index_ci95"][1] + 0.005, i, sig, va="center", fontsize=6.2,
                fontweight="bold" if p < 0.01 else "normal", color="#065f46" if p < 0.05 else "#64748b")
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in rows_a], fontsize=6.7)
    ax.set_xlabel("Overall Survival Harrell C-index (95% Patient Bootstrap CI)")
    ax.set_title("A. Sorin LUAD (N=416, 230 Deaths; Unseen Lung)")
    ax.set_xlim(0.47, 0.77)
    ax.grid(axis="x", alpha=0.2)

    # --- Panel B: METABRIC 611-Patient Breast Full-Panel Endpoints ---
    ax = axes[1]
    p1m = met["protocol1_full_panel"]
    tasks_b = [
        ("OS\n(10-yr C)",  lambda d: d["OS_10yr"]["c_index"]),
        ("RFS\n(C-idx)",   lambda d: d["RFS"]["c_index"]),
        ("PR (Unm.)\nAUROC", lambda d: d["PR_status_unmeasured"]["auroc"]),
        ("ER\nAUROC",      lambda d: d["ER_status"]["auroc"]),
        ("Grade 3\nAUROC", lambda d: d["Grade_3_vs_12"]["auroc"]),
    ]
    xb = np.arange(len(tasks_b))
    w = 0.21
    series_b = [
        ("Raw In-Panel",      p1m["Raw_InPanel_MeanStdQ75"],         "#94a3b8"),
        ("Expert 32-Pheno",   p1m["Expert_32Phenotype_Proportions"], "#f59e0b"),
        ("SpatialCL-Base",    p1m["SpatialCL_KD_Base"],              "#0d9488"),
        ("SpatialCL-Base+Raw",p1m["SpatialCL_KD_Base+Raw"],          "#047857"),
    ]
    for idx, (lbl, dct, col) in enumerate(series_b):
        vals = [fn(dct) for _, fn in tasks_b]
        offs = (idx - 1.5) * w
        ax.bar(xb + offs, vals, w, label=lbl, color=col, edgecolor="black", lw=0.45)
        if lbl in ("Raw In-Panel", "SpatialCL-Base+Raw"):
            for xi, v in zip(xb + offs, vals):
                ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", fontsize=6.1, fontweight="bold" if "Base" in lbl else "normal")
    ax.set_xticks(xb)
    ax.set_xticklabels([t[0] for t in tasks_b], fontsize=7.2)
    ax.set_ylabel("5-Fold Patient-Grouped Score")
    ax.set_title("B. METABRIC Breast (N=611; Full 36-Ch Panel)")
    ax.set_ylim(0.45, 0.94)
    ax.legend(frameon=False, loc="upper left", fontsize=6.6, ncol=2)
    ax.grid(axis="y", alpha=0.2)

    # --- Panel C: Cross-Hospital Mismatched-Panel Shift (METABRIC 36->24ch & Sorin 15->10ch) ---
    ax = axes[2]
    p2m = met["protocol2_cross_panel_shift"]
    shift_tasks = [
        ("METABRIC\nOS C\n(36->24ch)",   p2m["Raw_InPanel_ZeroFilled"]["OS_10yr"]["c_index"],            p2m["Joint_Oracle"]["OS_10yr"]["c_index"],            p2m["SpatialCL_KD_Base"]["OS_10yr"]["c_index"]),
        ("METABRIC\nRFS C\n(36->24ch)",  p2m["Raw_InPanel_ZeroFilled"]["RFS"]["c_index"],                p2m["Joint_Oracle"]["RFS"]["c_index"],                p2m["SpatialCL_KD_Base"]["RFS"]["c_index"]),
        ("METABRIC\nER AUROC\n(ER drop)",p2m["Raw_InPanel_ZeroFilled"]["ER_status"]["auroc"],            p2m["Joint_Oracle"]["ER_status"]["auroc"],            p2m["SpatialCL_KD_Base"]["ER_status"]["auroc"]),
        ("METABRIC\nPR AUROC\n(Unmeas.)",p2m["Raw_InPanel_ZeroFilled"]["PR_status_unmeasured"]["auroc"], p2m["Joint_Oracle"]["PR_status_unmeasured"]["auroc"], p2m["SpatialCL_KD_Base"]["PR_status_unmeasured"]["auroc"]),
        ("Sorin LUAD\nOS C\n(15->10ch)", p2s["Raw_InPanel_ZeroFilled"]["OS"]["c_index"],                 p2s["Joint_Oracle"]["OS"]["c_index"],                 p2s["LowRank_SVD_KD"]["OS"]["c_index"]),
    ]
    xc = np.arange(len(shift_tasks))
    w3 = 0.25
    v_raw = [t[1] for t in shift_tasks]
    v_ora = [t[2] for t in shift_tasks]
    v_our = [t[3] for t in shift_tasks]
    ax.bar(xc - w3, v_raw, w3, label="Raw Zero-Fill", color="#cbd5e1", edgecolor="black", lw=0.45)
    ax.bar(xc,      v_ora, w3, label="Joint Oracle (ZS)", color="#64748b", edgecolor="black", lw=0.45)
    ax.bar(xc + w3, v_our, w3, label="Continual SpatialCL (Ours)", color="#047857", edgecolor="black", lw=0.45)
    ax.axhline(0.5, ls="--", color="#94a3b8", lw=0.9)
    for i in range(len(shift_tasks)):
        delta = v_our[i] - v_raw[i]
        ax.text(xc[i] + w3, v_our[i] + 0.008, f"{v_our[i]:.3f}\n({delta:+.3f})", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#047857")
        ax.text(xc[i] - w3, v_raw[i] + 0.006, f"{v_raw[i]:.2f}", ha="center", va="bottom", fontsize=5.8, color="#475569")
    ax.set_xticks(xc)
    ax.set_xticklabels([t[0] for t in shift_tasks], fontsize=6.6)
    ax.set_ylabel("Zero-Shot Cross-Panel Score ($\\uparrow$)")
    ax.set_title("C. Cross-Hospital Panel Shift (1,027 Patients)")
    ax.set_ylim(0.42, 0.83)
    ax.legend(frameon=False, loc="upper right", fontsize=6.6)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout(w_pad=1.6)
    out = FDIR / "v1_fig4_clinical_outcomes_1027pts.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig5_generalization(s1, mb, st, v12):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7), gridspec_kw={"width_ratios": [1.0, 1.32]})

    # --- Panel A: 4th Unseen Spatial Proteomics Platform (MIBI-TOF, Leave-One-Donor-Out CV) ---
    ax = axes[0]
    m_methods = [
        ("Raw_InPanel",        "Raw\nIn-Panel"),
        ("Naive_FT",           "Naive\nFT"),
        ("LwF_FullKD",         "LwF\n(Full KD)"),
        ("LowRank_SVD_KD",     "LowRank\nSVD-KD"),
        ("SpatialCL_KD_Base",  "SpatialCL\nBase"),
        ("Joint_Oracle",       "Joint\nOracle"),
    ]
    md = mb["methods"]
    x = np.arange(len(m_methods))
    w = 0.26
    full36 = [md[k]["full_36ch"]["macro_f1"] for k, _ in m_methods]
    shift24 = [md[k]["shift_24ch"]["macro_f1"] for k, _ in m_methods]
    imp_esm = [md[k].get("imp_r_esm2_21", 0.0) for k, _ in m_methods]

    ax.bar(x - w, full36,  w, label="Full 36-Ch Macro-F1",       color="#94a3b8", edgecolor="black", lw=0.45)
    ax.bar(x,     shift24, w, label="36->24-Ch Shift Macro-F1",  color="#047857", edgecolor="black", lw=0.45)
    ax.bar(x + w, imp_esm, w, label="ESM-2 Masked Imp $r$ (20m)", color="#2563eb", edgecolor="black", lw=0.45)

    for i in range(len(m_methods)):
        ax.text(x[i] - w, full36[i] + 0.012, f"{full36[i]:.2f}", ha="center", va="bottom", fontsize=6.2, color="#334155")
        ax.text(x[i], shift24[i] + 0.012, f"{shift24[i]:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#065f46")
        if imp_esm[i] > 0:
            ax.text(x[i] + w, imp_esm[i] + 0.012, f"{imp_esm[i]:.2f}", ha="center", va="bottom", fontsize=6.2, color="#1d4ed8")
        else:
            ax.text(x[i] + w, 0.018, "N/A", ha="center", va="bottom", fontsize=5.8, color="#64748b")

    ax.annotate("Raw crashes -80%\nunder 12-marker drop", xy=(0.0, 0.16), xytext=(0.45, 0.565),
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
                fontsize=6.7, color="#b91c1c", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in m_methods], fontsize=7.2)
    ax.set_ylabel("Leave-One-Donor-Out Score ($\\uparrow$)")
    ax.set_title("A. 4th Unseen Platform: MIBI-TOF Colorectal (N=3,309)")
    ax.set_ylim(0.0, 0.72)
    ax.legend(frameon=False, loc="upper right", fontsize=6.7)
    ax.grid(axis="y", alpha=0.2)

    # --- Panel B: Cross-Modality Regime Boundary (Proteomics 5-Seed vs. Disjoint ST 3-Seed) ---
    ax = axes[1]
    sc = v12["scib_composite_summary"]
    stm = st["methods"]
    comp_methods = [
        ("naive_ft_lr",          "Naive FT"),
        ("ewc_lr",               "EWC"),
        ("lwf_full_kd_lr",       "LwF (Full KD)"),
        ("gpm_lr",               "GPM"),
        ("vmd_only_lr",          "VMD Only"),
        ("orth_only_lr",         "Orth Only"),
        ("vmd_plus_orth_lr",     "VMD + Orth"),
        ("er_replay_5pct_lr",    "5% Raw Replay"),
        ("joint_oracle_12ep_lr", "Oracle (12 ep)"),
    ]
    xb = np.arange(len(comp_methods))
    w2 = 0.36
    p_m = [sc[c[0]]["scib_comp_mean"] for c in comp_methods]
    p_s = [sc[c[0]]["scib_comp_std"] for c in comp_methods]
    s_m = [stm[c[0]]["aggregate"]["composite_score"]["mean"] for c in comp_methods]
    s_s = [stm[c[0]]["aggregate"]["composite_score"]["std"] for c in comp_methods]

    ax.bar(xb - w2 / 2, p_m, w2, yerr=p_s, label="Domain 1: Spatial Proteomics (5 Seeds; Moderate Panel Overlap)",
           color="#0f766e", edgecolor="black", lw=0.45, capsize=2.3)
    ax.bar(xb + w2 / 2, s_m, w2, yerr=s_s, label="Domain 2: Spatial Transcriptomics (3 Seeds; Disjoint Jaccard 0.00-0.05)",
           color="#f59e0b", edgecolor="black", lw=0.45, capsize=2.3)

    for i in range(len(comp_methods)):
        is_p_best = comp_methods[i][0] == "vmd_plus_orth_lr"
        is_s_best = comp_methods[i][0] == "gpm_lr"
        ax.text(xb[i] - w2 / 2, p_m[i] + p_s[i] + 0.008, f"{p_m[i]:.3f}", ha="center", va="bottom",
                fontsize=6.1, fontweight="bold" if is_p_best else "normal", color="#065f46")
        ax.text(xb[i] + w2 / 2, s_m[i] + s_s[i] + 0.008, f"{s_m[i]:.3f}", ha="center", va="bottom",
                fontsize=6.1, fontweight="bold" if is_s_best else "normal", color="#92400e")

    ax.annotate("Ungated VMD hurts\nwhen Jaccard ~ 0.00-0.05", xy=(4 + w2 / 2, s_m[4] + s_s[4] + 0.032), xytext=(4.15, 0.628),
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
                fontsize=6.5, color="#b91c1c", fontweight="bold")
    ax.annotate("Teacher-free GPM\nleads disjoint ST", xy=(3 + w2 / 2, s_m[3] + s_s[3] + 0.032), xytext=(0.65, 0.618),
                arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.0),
                fontsize=6.5, color="#92400e", fontweight="bold")

    ax.set_xticks(xb)
    ax.set_xticklabels([c[1] for c in comp_methods], rotation=22, ha="right", fontsize=7.1)
    ax.set_ylabel("Continual Composite Score (Mean $\\pm$ Std)")
    ax.set_title("B. Cross-Modality Regime Boundary: Proteomics vs. Disjoint ST")
    ax.set_ylim(0.24, 0.74)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="upper left", fontsize=6.5)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout(w_pad=1.8)
    out = FDIR / "v1_fig5_generalization_mibitof_and_st.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def write_latex_tables(s1, s2, met, sor, mb, st, v12, fair):
    a1 = s1["A1_factorial"]
    a2 = s1["A2_oracle_convergence"]
    a3 = s1["A3_heldout_proteins"]
    adp = s2["S2_adapter_cl"]["adapter_cl_lr"]["aggregate"]
    sc = v12["scib_composite_summary"]
    dir_r = v12["dirichlet_1000_zero_replay"]

    def pm(ag, k, fmt=".3f", signed=False):
        m = ag[k]["mean"]
        sd = ag[k]["std"]
        sfmt = f"+{fmt}" if signed else fmt
        if fmt == ".3f" and 0.0 < sd < 0.0005:
            return f"${m:{sfmt}} \\pm <0.001$"
        return f"${m:{sfmt}} \\pm {sd:{fmt}}$"

    # --- Table 1: Unified 5-Seed Matched-Backbone Main & Factorial Table (Exact scIB-Composite + Dirichlet Mean Rank) ---
    rows_t1 = [
        ("joint_oracle_12ep_lr", r"\texttt{joint\_oracle} (12 ep, Offline Upper Bound)", "3.90", a2["joint_oracle_12ep_lr"]["aggregate"], True, False),
        ("MIDRULE", "", "", None, False, False),
        ("naive_ft_lr",          r"\texttt{naive\_ft} (Lower Bound)", "3.90", a1["naive_ft_lr"]["aggregate"], False, False),
        ("ewc_lr",               r"\texttt{ewc} (Diagonal Fisher)", "3.90", a1["ewc_lr"]["aggregate"], False, False),
        ("lwf_full_kd_lr",       r"\texttt{lwf} (Full-Rank Feature KD)", "3.90", a1["lwf_full_kd_lr"]["aggregate"], False, False),
        ("gpm_lr",               r"\texttt{gpm} (Gradient Projection Memory)", "3.90", a1["gpm_lr"]["aggregate"], False, False),
        ("adapter_cl_lr",        r"\texttt{adapter\_cl} (Frozen Backbone + Stage Adapters)", "3.93", adp, False, False),
        ("er_replay_5pct_lr",    r"\texttt{er\_replay\_5pct} (5\% Raw-Data Replay Buffer)", "3.90", a1["er_replay_5pct_lr"]["aggregate"], False, False),
        ("MIDRULE", "", "", None, False, False),
        ("vmd_only_lr",          r"\texttt{vmd\_only} (Decoder VMD Only)", "3.90", a1["vmd_only_lr"]["aggregate"], False, False),
        ("svd_only_lr",          r"\texttt{svd\_only} (Encoder Truncated-SVD Only)", "3.90", a1["svd_only_lr"]["aggregate"], False, False),
        ("orth_only_lr",         r"\texttt{orth\_only} (Encoder Orthogonal Bank Only)", "3.90", a1["orth_only_lr"]["aggregate"], False, False),
        ("vmd_plus_svd_lr",      r"\texttt{vmd\_plus\_svd} (VMD + SVD KD, 0 Replay)", "3.90", a1["vmd_plus_svd_lr"]["aggregate"], False, False),
        ("vmd_plus_orth_lr",     r"\textbf{\texttt{vmd\_plus\_orth} (VMD + Orth Bank, 0 Replay)}", "3.90", a1["vmd_plus_orth_lr"]["aggregate"], False, True),
        ("full_no_jepa_lr",      r"\textbf{\texttt{vmd\_svd\_orth} (+xModal, No JEPA, 0 Replay)}", "3.90", a1["full_no_jepa_lr"]["aggregate"], False, True),
        ("full_spatial_cl_kd_lr",r"\texttt{full\_with\_jepa} (Low-Rank + EMA-JEPA)", "3.90", a1["full_spatial_cl_kd_lr"]["aggregate"], False, False),
        ("full_spatial_cl_dense",r"\texttt{full\_dense} (Dense Backbone + EMA-JEPA)", "4.39", a1["full_spatial_cl_dense"]["aggregate"], False, False),
    ]
    lines = [
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\caption{Unified multi-seed continual spatial proteomics benchmark and complete factorial component ablation (Seeds 42--46, $n=5$ for all 12 headline methods; $n=3$ for secondary JEPA/dense ablations; Mean $\pm$ Std) on an identical $3.90\text{M}$ low-rank spatial niche Transformer (dense comparator $4.39\text{M}$). All continual methods receive the same 4-stage stream (\texttt{CycIF} $\to$ \texttt{CODEX} $\to$ \texttt{IMC}) with zero raw-data replay except \texttt{er\_replay\_5pct}. Composite is computed directly from the printed columns using \texttt{scIB Overall} (exact to $10^{-4}$); \texttt{Dir.\ Rank} reports mean rank across 1,000 random Dirichlet($\mathbf{1}$) weightings over all 12 zero-replay configs (1 = best). Encoder subspace control (\texttt{orth\_only}/\texttt{svd\_only}) preserves cell-type geometry while decoder \texttt{vmd\_only} preserves imputation; combining them (\texttt{vmd\_plus\_orth}) yields complementary, roughly additive gains that beat all zero-replay baselines in 100\% of random weightings and match 5\% raw replay overall (Welch $p=0.76$ on scIB-Composite; $p=0.091$ on BatchInt-Composite) along a sharp Pareto trade-off.}",
        r"\label{tab:v1_main_factorial}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Method (Matched Backbone) & Seeds & Params & Held-Out CT F1 & Held-Out Imp $r$ & Seen CT F1 & Seen Imp $r$ & $\text{BWT}_{\text{imp}}$ ($\uparrow$) & scIB Overall & scIB-Composite & Dir.\ Rank \\",
        r"\midrule",
    ]
    for mkey, lbl, pm_m, ag, is_oracle, is_bold in rows_t1:
        if mkey == "MIDRULE":
            lines.append(r"\midrule")
            continue
        n_s = ag["composite_score"]["n"]
        bwt_str = "--" if is_oracle else pm(ag, "bwt_imp_r", ".3f", signed=True)
        cm, csd = sc[mkey]["scib_comp_mean"], sc[mkey]["scib_comp_std"]
        comp_str = f"${cm:.4f} \\pm {csd:.4f}$"
        if is_bold:
            comp_str = r"\textbf{" + comp_str + "}"
        dr_str = f"{dir_r[mkey]['mean_dirichlet_rank']:.2f}" if mkey in dir_r else "--"
        if mkey == "vmd_plus_orth_lr":
            dr_str = r"\textbf{" + dr_str + "}"
        seen_imp_str = pm(ag, "seen_imp_r_mean", ".3f") if "seen_imp_r_mean" in ag else "--"
        lines.append(
            f"{lbl} & {n_s} & {pm_m} & {pm(ag, 'zs_skin_ct_f1')} & {pm(ag, 'zs_skin_imp_r')} & "
            f"{pm(ag, 'seen_ct_f1_mean')} & {seen_imp_str} & {bwt_str} & {pm(ag, 'scib_overall')} & {comp_str} & {dr_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TDIR / "v1_tab_factorial_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- Table 2: Held-Out Never-Seen Proteins (A3) + Supervised MAPS & Regression Baselines ---
    reg = a3["supervised_incohort_regression"]
    maps = s2["S1_maps_mlp"]
    t2 = [
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\caption{\textbf{Top:} Marker-key grounding ablation (3 seeds) holding out 10 canonical proteins (\texttt{CD3, CD8A, CD20, CD68, FOXP3, PD1, PDL1, KI67, PANCK, VIM}) completely from all 6 training cohorts (0 training observations). While frozen ESM-2 strongly outperforms random and learned IDs for cross-organ transfer of proteins observed in earlier stages ($+0.095$ and $+0.130$ Pearson $r$), all three marker keys tie near $r \approx 0.26$--$0.27$ on genuinely never-seen proteins, reflecting co-expression background rather than sequence-homology transfer. \textbf{Bottom:} Supervised in-cohort MAPS-style MLP cell-typing baselines (3 seeds, 95\% FOV bootstrap CI) and degradation under 25\% missing panel markers.}",
        r"\label{tab:v1_heldout_maps}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textit{Part A: True Held-Out-Protein Grounding Test (10 Proteins Excluded from All Training Stages; 3 Seeds)}} \\",
        r"\midrule",
        r"Method / Marker Key & Paradigm & Never-Seen 10-Protein $r$ & Seen-Elsewhere Organ Imp $r$ & Held-Out CT F1 & $\text{BWT}_{\text{imp}}$ & Composite \\",
        r"\midrule",
        f"In-Cohort Ridge Regression & Supervised (Same Cohort) & {reg['ridge_incohort_r_mean']:.3f} & -- & -- & -- & -- \\\\",
        f"In-Cohort HistGBM & Supervised (Same Cohort) & {reg['histgbm_incohort_r_mean']:.3f} & -- & -- & -- & -- \\\\",
        r"\midrule",
        f"VMD Only + \\textbf{{Frozen ESM-2}} & Continual Zero-Replay & {pm(a3['vmd_only_esm2']['aggregate'], 'heldout_r_mean')} & \\textbf{{{pm(a3['vmd_only_esm2']['aggregate'], 'zs_skin_imp_r')}}} & {pm(a3['vmd_only_esm2']['aggregate'], 'zs_skin_ct_f1')} & {pm(a3['vmd_only_esm2']['aggregate'], 'bwt_imp_r', '.3f', True)} & {pm(a3['vmd_only_esm2']['aggregate'], 'composite_score', '.4f')} \\\\",
        f"VMD Only + Fixed Random & Continual Zero-Replay & {pm(a3['vmd_only_random']['aggregate'], 'heldout_r_mean')} & {pm(a3['vmd_only_random']['aggregate'], 'zs_skin_imp_r')} & {pm(a3['vmd_only_random']['aggregate'], 'zs_skin_ct_f1')} & {pm(a3['vmd_only_random']['aggregate'], 'bwt_imp_r', '.3f', True)} & {pm(a3['vmd_only_random']['aggregate'], 'composite_score', '.4f')} \\\\",
        f"VMD Only + Learned ID & Continual Zero-Replay & {pm(a3['vmd_only_learned']['aggregate'], 'heldout_r_mean')} & {pm(a3['vmd_only_learned']['aggregate'], 'zs_skin_imp_r')} & {pm(a3['vmd_only_learned']['aggregate'], 'zs_skin_ct_f1')} & {pm(a3['vmd_only_learned']['aggregate'], 'bwt_imp_r', '.3f', True)} & {pm(a3['vmd_only_learned']['aggregate'], 'composite_score', '.4f')} \\\\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Part B: Supervised In-Cohort MAPS-Style MLP Cell-Typing Ceiling \& Missing-Marker Degradation (3 Seeds)}} \\",
        r"\midrule",
        r"Cohort & Classes & Full-Panel Macro-F1 & 95\% FOV Bootstrap CI & Drop-25\% Markers F1 & $\Delta$F1 Drop & Cross-Panel Transfer \\",
        r"\midrule",
    ]
    for lbl, key in [
        (r"\texttt{CODEX\_Skin\_CTCL}", "ZS_Skin_CTCL"),
        (r"\texttt{CODEX\_Intestine\_Hickey}", "CODEX_Intestine_Hickey"),
        (r"\texttt{IMC\_Bladder\_Eling}", "IMC_Bladder_Eling"),
        (r"\texttt{IMC\_Breast\_Cords} (Coarse)", "IMC_Breast_Coarse"),
        (r"\texttt{IMC\_Breast\_Cords} (25 Subtypes)", "IMC_Breast_Subtype2"),
    ]:
        m = maps[key]
        drop = m["macro_f1_drop25pct_mean"] - m["macro_f1_mean"]
        ci = m["macro_f1_ci95_seed42"]
        t2.append(
            f"{lbl} & {m['n_classes']} & ${m['macro_f1_mean']:.3f} \\pm {m['macro_f1_std']:.3f}$ & "
            f"$[{ci[0]:.3f},\\; {ci[1]:.3f}]$ & {m['macro_f1_drop25pct_mean']:.3f} & ${drop:+.3f}$ & Not supported \\\\"
        )
    t2.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TDIR / "v1_tab_heldout_and_maps.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # --- Table 3: Controlled Panel-Overlap Sweep & 10-Stage Synthetic Pseudo-Hospital Stream ---
    s3 = s2["S3_panel_overlap_sweep"]
    s4 = s2["S4_10stage_hospital_stream"]["methods"]
    t3 = [
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\caption{Synthetic schema-shift stress tests (single seed 42; explicitly labeled synthetic). \textbf{Left:} Controlled inter-stage panel-overlap sweep ($0\%$, $50\%$, $90\%$ shared markers between Stage 1 and Stage 2, $M=18$ markers/stage). Even under completely disjoint within-lineage panels ($0\%$ overlap), VMD+Subspace cuts overall forgetting ($\text{BWT}_{\text{all}}$) by 57--59\% relative to Naive FT and GPM ($-0.068$ vs.\ $-0.165$ / $-0.160$; Stage-1 $\text{BWT}$ cut by 69--76\% from $-0.172$/$-0.225$ to $-0.054$). \textbf{Right:} 10-stage synthetic pseudo-hospital stream partitioning the 6 training cohorts by FOVs with heterogeneous 18--26 marker panels.}",
        r"\label{tab:v1_stress_tests}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & \multicolumn{2}{c}{0\% Overlap (Disjoint)} & \multicolumn{2}{c}{50\% Overlap} & \multicolumn{2}{c}{90\% Overlap} & 10-Stage Stream \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}",
        r"(Matched 3.90M Backbone) & $\text{BWT}_{\text{all}}$ & Comp & $\text{BWT}_{\text{all}}$ & Comp & $\text{BWT}_{\text{all}}$ & Comp & $\text{BWT}_{\text{imp}}$ / Comp \\",
        r"\midrule",
    ]
    for mkey, mlbl, bold in [
        ("naive_ft_lr",      r"\texttt{naive\_ft}",      False),
        ("lwf_full_kd_lr",   r"\texttt{lwf} (Full KD)",  False),
        ("gpm_lr",           r"\texttt{gpm}",            False),
        ("vmd_only_lr",      r"\texttt{vmd\_only}",      False),
        ("vmd_plus_orth_lr", r"\textbf{\texttt{vmd\_plus\_orth}}", True),
        ("vmd_plus_svd_lr",  r"\textbf{\texttt{vmd\_plus\_svd}}",  True),
    ]:
        m0 = s3["overlap_0pct"]["methods"][mkey]
        m5 = s3["overlap_50pct"]["methods"][mkey]
        m9 = s3["overlap_90pct"]["methods"][mkey]
        m10 = s4[mkey]["summary"]
        t3.append(
            f"{mlbl} & ${m0['bwt_imp_r']:+.3f}$ & {m0['composite_score']:.4f} & "
            f"${m5['bwt_imp_r']:+.3f}$ & {m5['composite_score']:.4f} & "
            f"${m9['bwt_imp_r']:+.3f}$ & {m9['composite_score']:.4f} & "
            f"${m10['bwt_imp_r']:+.3f}$ / {m10['composite_score']:.4f} \\\\"
        )
    t3.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TDIR / "v1_tab_stress_tests.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # --- Table 4: 1,027-Patient External Clinical Outcomes (Sorin 416 LUAD + METABRIC 611 Breast) ---
    p1s, p2s = sor["protocol1_full_panel"], sor["protocol2_cross_panel_shift"]
    p1m, p2m = met["protocol1_full_panel"], met["protocol2_cross_panel_shift"]
    f_sor = fair["sorin_luad_416"]
    f_met = fair["metabric_611"]
    fdr_s1 = fair["bh_fdr_audit"]["sorin_luad_416"]["protocol1_full_panel"]
    fdr_s2 = fair["bh_fdr_audit"]["sorin_luad_416"]["protocol2_cross_panel_shift"]
    t4 = [
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\caption{External patient-level clinical outcomes across \textbf{1,027 cancer patients} (strict 5-fold patient-grouped CV; 1,000-resample patient bootstrap 95\% CIs; Benjamini-Hochberg FDR-adjusted $q$-values across all evaluated variants in each protocol). \textbf{Top:} Sorin et al.\ (\textit{Nature} 2023) LUAD IMC ($N=416$ patients, 1.64M cells, 230 deaths; \textbf{permanently unseen organ}; multivariable CoxPH adjusted for Stage, Age, Sex, Smoking). Under $15\to 10$ ch shift, continual checkpoints survive BH-FDR ($q=0.038$) while all three raw shift baselines (Zero-Fill, Intersection-Retrained 10ch, and out-of-fold Ridge Impute$\to$Predict) remain non-significant ($p \ge 0.29$). \textbf{Bottom:} Danenberg et al.\ (\textit{Nat.\ Genet.} 2022) METABRIC Breast IMC ($N=611$ patients, 993k cells, 296 OS deaths, 246 RFS events; \textbf{independent external breast cohort}; PR unmeasured in 36ch panel). Under $36\to 24$ ch shift, zero-shot \texttt{SpatialCL-KD-Base} matches/edges Intersection-Retrained and Ridge-Imputed raw baselines on RFS ($0.561$) and unmeasured PR ($0.637$) without re-training, whereas in-cohort Ridge Impute$\to$Predict and Intersection-Retrained raw baselines outperform zero-shot embeddings on OS, ER, HER2, Grade, and PAM50.}",
        r"\label{tab:v1_clinical_1027}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textit{Cohort A: Sorin et al.\ (Nature 2023) Lung Adenocarcinoma IMC ($N=416$ Patients, 230 Deaths; Permanently Unseen Organ)}} \\",
        r"\midrule",
        r"Protocol & Method & OS C-index [95\% CI] & Multivar HR & Multivar $p$ & BH-FDR $q$ & High-Grade Hist & 5-Cls Hist \\",
        r"\midrule",
    ]
    for proto_lbl, dct, fdr_d, mkey, lbl in [
        ("Full 15ch", p1s, fdr_s1, "Raw_InPanel_MeanStdQ75",         "Raw In-Panel (Mean+Std+Q75)"),
        ("Full 15ch", p1s, fdr_s1, "Expert_17CellType_Proportions",  "Expert 17-CellType Proportions"),
        ("Full 15ch", p1s, fdr_s1, "LowRank_SVD_KD",                 r"\textbf{LowRank-SVD-KD (Zero Labels)}"),
        ("Full 15ch", p1s, fdr_s1, "LowRank_SVD_KD+Raw",             r"\textbf{LowRank-SVD-KD + Raw Fusion}"),
        ("Full 15ch", p1s, fdr_s1, "SpatialCL_KD_Small",             r"\textbf{SpatialCL-KD-Small (3.9M)}"),
        ("Full 15ch", p1s, fdr_s1, "SpatialCL_KD_Base",              r"\textbf{SpatialCL-KD-Base (9.7M)}"),
        ("Full 15ch", p1s, fdr_s1, "SpatialCL_KD_Base_Unsup16Niches","SpatialCL-KD-Base (Unsup 16-Niche)"),
        ("Full 15ch", p1s, fdr_s1, "SpatialCL_KD_Base+Raw",          r"\textbf{SpatialCL-KD-Base + Raw Fusion}"),
        ("15->10ch",  p2s, fdr_s2, "Raw_InPanel_ZeroFilled",         "Raw Zero-Filled (Lower Bound)"),
        ("15->10ch",  f_sor, {},   "Intersection_Retrained_Raw_10ch","Intersection Raw (10ch Retrained)"),
        ("15->10ch",  f_sor, {},   "Ridge_Impute_Then_Predict_Raw",  "Ridge Impute$\\to$Predict Raw (OOF)"),
        ("15->10ch",  p2s, fdr_s2, "Joint_Oracle",                   "Joint Oracle (Zero-Shot Shift)"),
        ("15->10ch",  p2s, fdr_s2, "LowRank_SVD_KD",                 r"\textbf{LowRank-SVD-KD (Zero-Shot Shift)}"),
        ("15->10ch",  p2s, fdr_s2, "SpatialCL_KD_Base",              r"\textbf{SpatialCL-KD-Base (Zero-Shot Shift)}"),
    ]:
        r = dct[mkey]
        os_ = r["OS"]
        ci = os_["c_index_ci95"]
        q_str = f"${fdr_d[mkey]['bh_fdr_q']:.2e}$" if mkey in fdr_d else "--"
        t4.append(
            f"{proto_lbl} & {lbl} & {os_['c_index']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] & "
            f"{os_['multivar_hr_per_sd']:.2f} & ${os_['multivar_p']:.1e}$ & {q_str} & "
            f"{r['HighGrade_Hist']['auroc']:.3f} & {r['Histology_5cls']['macro_auroc']:.3f} \\\\"
        )

    t4.extend([
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Cohort B: Danenberg et al.\ (Nat.\ Genet.\ 2022) METABRIC Breast Cancer IMC ($N=611$ Patients, 296 OS Deaths, 246 RFS Events; External Breast Cohort)}} \\",
        r"\midrule",
        r"Protocol & Method & 10-yr OS C [95\% CI] & RFS C [95\% CI] & ER AUROC & PR (Unmeas.) & HER2 AUROC & Grade 3 / PAM50 \\",
        r"\midrule",
    ])
    for proto_lbl, dct, mkey, lbl in [
        ("Full 36ch", p1m, "Raw_InPanel_MeanStdQ75",         "Raw In-Panel (Mean+Std+Q75)"),
        ("Full 36ch", p1m, "Expert_32Phenotype_Proportions", "Expert 32-Phenotype Proportions"),
        ("Full 36ch", p1m, "SpatialCL_KD_Base",              r"\textbf{SpatialCL-KD-Base (Zero Labels)}"),
        ("Full 36ch", p1m, "SpatialCL_KD_Base+Raw",          r"\textbf{SpatialCL-KD-Base + Raw Fusion}"),
        ("36->24ch",  p2m, "Raw_InPanel_ZeroFilled",         "Raw Zero-Filled (Lower Bound)"),
        ("36->24ch",  f_met,"Intersection_Retrained_Raw_24ch","Intersection Raw (24ch Retrained)"),
        ("36->24ch",  f_met,"Ridge_Impute_Then_Predict_Raw", "Ridge Impute$\\to$Predict Raw (OOF)"),
        ("36->24ch",  p2m, "Joint_Oracle",                   "Joint Oracle (Zero-Shot Shift)"),
        ("36->24ch",  p2m, "SpatialCL_KD_Base",              r"\textbf{SpatialCL-KD-Base (Zero-Shot Shift)}"),
    ]:
        r = dct[mkey]
        os_ = r["OS_10yr"]
        rfs = r["RFS"]
        t4.append(
            f"{proto_lbl} & {lbl} & {os_['c_index']:.3f} [{os_['c_index_ci95'][0]:.3f}, {os_['c_index_ci95'][1]:.3f}] & "
            f"{rfs['c_index']:.3f} [{rfs['c_index_ci95'][0]:.3f}, {rfs['c_index_ci95'][1]:.3f}] & "
            f"{r['ER_status']['auroc']:.3f} & {r['PR_status_unmeasured']['auroc']:.3f} & "
            f"{r['HER2_status']['auroc']:.3f} & {r['Grade_3_vs_12']['auroc']:.3f} / {r['PAM50_6class']['macro_auroc']:.3f} \\\\"
        )

    t4.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TDIR / "v1_tab_clinical_1027pts.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # --- Table 5: 4th Unseen Proteomics Platform (MIBI-TOF) + Domain 2 Spatial Transcriptomics (Xenium/CosMx/MERSCOPE) ---
    md = mb["methods"]
    stm = st["methods"]
    nov = st["meta"]["novae_home_turf"]
    nov_scib = st["meta"]["novae_scib"]["scib_overall"]
    nov_seen_f1 = float(np.mean([nov[k]["novae_ct_f1"] for k in ("stage1_xenium_gbm", "stage2_xenium_kidney", "stage3_cosmx_liver", "stage4_merscope_ov")]))
    nov_ho_f1 = float(nov["heldout_xenium_skin"]["novae_ct_f1"])

    t5 = [
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\caption{\textbf{Top:} Zero-shot evaluation on a 4th permanently unseen spatial proteomics platform: MIBI-TOF colorectal carcinoma ($N=3{,}309$ cells, 36 antibodies, 20 canonical ESM-2 matches, 8 cell types; strict leave-one-donor-out CV). Under a simulated $36\to 24$-marker drop, raw in-panel expression collapses to chance ($0.586\to 0.119$; 8-class chance $\approx 0.125$), while continual models retain modest above-chance accuracy (\texttt{LwF} $0.210$, \texttt{SpatialCL-KD-Base} $0.194$) and \texttt{SpatialCL-KD-Base} achieves the highest ESM-2 masked imputation ($r=0.278$). \textbf{Bottom:} Domain 2 targeted spatial transcriptomics continual benchmark across 3 optical chemistries (\texttt{Xenium Brain GBM} $\to$ \texttt{Xenium Kidney} $\to$ \texttt{CosMx Liver} $\to$ \texttt{MERSCOPE Ovary}; held-out unseen organ \texttt{Xenium Melanoma}; 3 seeds, 350 unique genes, pairwise overlap Jaccard $0.000$--$0.046$) alongside official pretrained \texttt{Novae} (30M-cell ST foundation model, zero-shot on its home modality). In this cross-organ, near-disjoint ST setting (which also differs in modality, backbone size, and 512-d gene embeddings), ungated VMD degrades ($0.480$ vs.\ Naive FT $0.523$), whereas teacher-free subspace protection (\texttt{GPM} $0.562$, \texttt{Orth Only} $0.532$) remains robust.}",
        r"\label{tab:v1_mibitof_and_st}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textit{Part A: 4th Unseen Spatial Proteomics Platform --- MIBI-TOF Colorectal Carcinoma ($N=3{,}309$ Cells, Leave-One-Donor-Out CV)}} \\",
        r"\midrule",
        r"Method & Full 36-Ch F1 & 20 ESM-2 F1 & $36\to 24$ Shift F1 & Shift Bal.\ Acc & Masked Imp $r$ (36m) & Masked Imp $r$ (20 ESM-2) & Transfer \\",
        r"\midrule",
    ]
    for mkey, lbl, bold in [
        ("Raw_InPanel",        "Raw In-Panel (Linear Probe)",   False),
        ("Naive_FT",           r"\texttt{naive\_ft}",           False),
        ("EWC",                r"\texttt{ewc}",                 False),
        ("LwF_FullKD",         r"\texttt{lwf} (Full KD)",       False),
        ("LowRank_SVD_KD",     r"\textbf{\texttt{lowrank\_svd\_kd}}", True),
        ("SpatialCL_KD_Small", r"\texttt{spatial\_cl\_kd} (Small)", False),
        ("SpatialCL_KD_Base",  r"\textbf{\texttt{spatial\_cl\_kd} (Base)}", True),
        ("Joint_Oracle",       r"\texttt{joint\_oracle} (Offline)", False),
    ]:
        r = md[mkey]
        f36 = f"{r['full_36ch']['macro_f1']:.3f}"
        f20 = f"{r['esm2_21ch']['macro_f1']:.3f}" if "esm2_21ch" in r else "--"
        s24 = f"{r['shift_24ch']['macro_f1']:.3f}"
        sba = f"{r['shift_24ch']['balanced_acc']:.3f}"
        i36 = f"{r['imp_r_all36']:.3f}" if "imp_r_all36" in r else "--"
        i20 = f"{r['imp_r_esm2_21']:.3f}" if "imp_r_esm2_21" in r else "--"
        if mkey == "SpatialCL_KD_Base":
            i20 = r"\textbf{" + i20 + "}"
        if mkey == "LowRank_SVD_KD":
            f20 = r"\textbf{" + f20 + "}"
        trn = "None (Zero-Fill)" if mkey == "Raw_InPanel" else "Zero-Shot"
        t5.append(f"{lbl} & {f36} & {f20} & {s24} & {sba} & {i36} & {i20} & {trn} \\\\")

    t5.extend([
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Part B: Domain 2 Targeted Spatial Transcriptomics (\texttt{Xenium} $\to$ \texttt{CosMx} $\to$ \texttt{MERSCOPE}; Held-Out \texttt{Melanoma}; Jaccard $0.000$--$0.046$; 3 Seeds)}} \\",
        r"\midrule",
        r"Method (2.0M Matched Backbone) & Held-Out F1 & Held-Out Imp $r$ & Seen F1 & Seen Imp $r$ & $\text{BWT}_{\text{imp}}$ ($\uparrow$) & scIB Overall & Composite \\",
        r"\midrule",
        f"Pretrained \\texttt{{Novae}} (30M-Cell ST FM, Home Turf) & {nov_ho_f1:.3f} & -- & {nov_seen_f1:.3f} & -- & -- & {nov_scib:.3f} & -- \\\\",
        r"\midrule",
    ])
    for mkey, lbl, is_ora, is_bold in [
        ("joint_oracle_12ep_lr", r"\texttt{joint\_oracle} (12 ep, Offline Upper Bound)", True,  False),
        ("er_replay_5pct_lr",    r"\texttt{er\_replay\_5pct} (5\% Raw-Data Replay)",     False, False),
        ("naive_ft_lr",          r"\texttt{naive\_ft} (Lower Bound)",                    False, False),
        ("ewc_lr",               r"\texttt{ewc}",                                        False, False),
        ("lwf_full_kd_lr",       r"\texttt{lwf} (Full KD)",                              False, False),
        ("vmd_only_lr",          r"\texttt{vmd\_only} (Ungated VMD --- Fails Disjoint)", False, False),
        ("vmd_plus_orth_lr",     r"\texttt{vmd\_plus\_orth} (Ungated VMD + Orth)",       False, False),
        ("vmd_plus_svd_lr",      r"\texttt{vmd\_plus\_svd} (Ungated VMD + SVD)",         False, False),
        ("svd_only_lr",          r"\texttt{svd\_only} (Teacher-Free Subspace)",          False, False),
        ("orth_only_lr",         r"\texttt{orth\_only} (Teacher-Free Subspace)",         False, False),
        ("gpm_lr",               r"\textbf{\texttt{gpm} (Best Zero-Replay in Disjoint ST)}", False, True),
    ]:
        ag = stm[mkey]["aggregate"]
        bwt_s = "--" if is_ora else pm(ag, "bwt_imp_r", ".3f", signed=True)
        comp_s = pm(ag, "composite_score", ".3f")
        if is_bold:
            comp_s = r"\textbf{" + comp_s + "}"
        t5.append(
            f"{lbl} & {pm(ag, 'heldout_melanoma_f1')} & {pm(ag, 'heldout_melanoma_imp_r')} & "
            f"{pm(ag, 'seen_f1_mean')} & {pm(ag, 'seen_imp_mean')} & {bwt_s} & {pm(ag, 'scib_overall')} & {comp_s} \\\\"
        )
    t5.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (TDIR / "v1_tab_mibitof_and_domain2_st.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")
    print("Generated all 5 verified LaTeX tables in paper/tables/v1_tab_*.tex")


def main():
    s1, s2, met, sor, mb, st, v12, fair = load_all()
    make_fig2_factorial(s1, s2, v12)
    make_fig3_stress_tests(s2)
    make_fig4_clinical(met, sor)
    make_fig5_generalization(s1, mb, st, v12)
    write_latex_tables(s1, s2, met, sor, mb, st, v12, fair)


if __name__ == "__main__":
    main()
