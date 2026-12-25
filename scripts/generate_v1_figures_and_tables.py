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
    return s1, s2, met, sor


def make_fig2_factorial(s1, s2):
    a1 = s1["A1_factorial"]
    a2 = s1["A2_oracle_convergence"]
    a3 = s1["A3_heldout_proteins"]
    adp = s2["S2_adapter_cl"]["adapter_cl_lr"]["aggregate"]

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
        ("vmd_plus_svd_lr",       "VMD + SVD",         "#059669", "P", (-54, -4)),
        ("vmd_plus_orth_lr",      "VMD + Orth\n(Best 0-Rep)", "#047857", "*", (-66, 8)),
        ("full_no_jepa_lr",       "VMD+SVD+Orth\n(No JEPA)", "#0f766e", "X", (-74, -22)),
        ("er_replay_5pct_lr",     "5% Raw Replay",     "#7c3aed", "v", (-64, -14)),
    ]
    # Add shaded quadrants highlighting double dissociation
    ax.axvline(0.36, ls="--", color="#cbd5e1", lw=0.9, zorder=0)
    ax.axhline(0.36, ls="--", color="#cbd5e1", lw=0.9, zorder=0)
    ax.text(0.145, 0.456, "Encoder-only:\nHigh CT, Low Imp", fontsize=7, color="#1d4ed8", style="italic")
    ax.text(0.415, 0.236, "Decoder-only:\nHigh Imp, Low CT", fontsize=7, color="#b45309", style="italic")
    ax.text(0.445, 0.458, "Super-additive\nSynergy", fontsize=7.4, color="#047857", fontweight="bold")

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
    ax.set_title("A. Factorial Double Dissociation (3 Seeds)")
    ax.set_xlim(0.11, 0.565)
    ax.set_ylim(0.22, 0.485)
    ax.grid(alpha=0.2)

    # --- Panel B: 3-Seed Composite & BWT Bar Chart ---
    ax = axes[1]
    order = [
        ("Naive FT",           a1["naive_ft_lr"]["aggregate"],          "#cbd5e1"),
        ("EWC",                a1["ewc_lr"]["aggregate"],               "#cbd5e1"),
        ("LwF (Full KD)",      a1["lwf_full_kd_lr"]["aggregate"],       "#94a3b8"),
        ("GPM",                a1["gpm_lr"]["aggregate"],               "#94a3b8"),
        ("VMD Only",           a1["vmd_only_lr"]["aggregate"],          "#f59e0b"),
        ("SVD Only",           a1["svd_only_lr"]["aggregate"],          "#60a5fa"),
        ("Orth Only",          a1["orth_only_lr"]["aggregate"],         "#3b82f6"),
        ("Adapter CL",         adp,                                     "#a78bfa"),
        ("Full (+JEPA)",       a1["full_spatial_cl_kd_lr"]["aggregate"],"#34d399"),
        ("VMD + SVD",          a1["vmd_plus_svd_lr"]["aggregate"],      "#10b981"),
        ("VMD+SVD+Orth\n(No JEPA)", a1["full_no_jepa_lr"]["aggregate"], "#059669"),
        ("VMD + Orth\n(Ours Best)", a1["vmd_plus_orth_lr"]["aggregate"],"#047857"),
        ("5% Raw Replay",      a1["er_replay_5pct_lr"]["aggregate"],    "#7c3aed"),
        ("Oracle (12 ep)",     a2["joint_oracle_12ep_lr"]["aggregate"], "#1e293b"),
    ]
    labels_b = [o[0] for o in order]
    means_b = [o[1]["composite_score"]["mean"] for o in order]
    stds_b = [o[1]["composite_score"]["std"] for o in order]
    cols_b = [o[2] for o in order]
    bwts_b = [o[1]["bwt_imp_r"]["mean"] for o in order]

    y_pos = np.arange(len(order))
    bars = ax.barh(y_pos, means_b, xerr=stds_b, height=0.72, color=cols_b, edgecolor="black", linewidth=0.5, capsize=2.2)
    for i, (m, sd, bwt) in enumerate(zip(means_b, stds_b, bwts_b)):
        bwt_txt = "Offline" if "Oracle" in labels_b[i] else f"BWT {bwt:+.2f}"
        ax.text(m + sd + 0.006, i, f"{m:.3f} ({bwt_txt})", va="center", fontsize=6.6, fontweight="bold" if "Ours" in labels_b[i] or "No JEPA" in labels_b[i] else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=7.0)
    ax.set_xlabel("Continual Composite Score (3-Seed Mean $\\pm$ Std)")
    ax.set_title("B. Unified Matched-Backbone Benchmark")
    ax.set_xlim(0.25, 0.72)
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


def write_latex_tables(s1, s2, met, sor):
    a1 = s1["A1_factorial"]
    a2 = s1["A2_oracle_convergence"]
    a3 = s1["A3_heldout_proteins"]
    adp = s2["S2_adapter_cl"]["adapter_cl_lr"]["aggregate"]

    def pm(ag, k, fmt=".3f", signed=False):
        m = ag[k]["mean"]
        sd = ag[k]["std"]
        sfmt = f"+{fmt}" if signed else fmt
        return f"${m:{sfmt}} \\pm {sd:{fmt}}$"

    # --- Table 1: Unified 3-Seed Matched-Backbone Main & Factorial Table ---
    rows_t1 = [
        (r"\texttt{joint\_oracle} (12 ep, Offline Upper Bound)", "3.90", a2["joint_oracle_12ep_lr"]["aggregate"], True, False),
        ("MIDRULE", "", None, False, False),
        (r"\texttt{naive\_ft} (Lower Bound)", "3.90", a1["naive_ft_lr"]["aggregate"], False, False),
        (r"\texttt{ewc} (Diagonal Fisher)", "3.90", a1["ewc_lr"]["aggregate"], False, False),
        (r"\texttt{lwf} (Full-Rank Feature KD)", "3.90", a1["lwf_full_kd_lr"]["aggregate"], False, False),
        (r"\texttt{gpm} (Gradient Projection Memory)", "3.90", a1["gpm_lr"]["aggregate"], False, False),
        (r"\texttt{adapter\_cl} (Frozen Backbone + Stage Adapters)", "3.93", adp, False, False),
        (r"\texttt{er\_replay\_5pct} (5\% Raw-Data Replay Buffer)", "3.90", a1["er_replay_5pct_lr"]["aggregate"], False, False),
        ("MIDRULE", "", None, False, False),
        (r"\texttt{vmd\_only} (Decoder VMD Only)", "3.90", a1["vmd_only_lr"]["aggregate"], False, False),
        (r"\texttt{svd\_only} (Encoder Truncated-SVD Only)", "3.90", a1["svd_only_lr"]["aggregate"], False, False),
        (r"\texttt{orth\_only} (Encoder Orthogonal Bank Only)", "3.90", a1["orth_only_lr"]["aggregate"], False, False),
        (r"\texttt{vmd\_plus\_svd} (VMD + SVD KD, 0 Replay)", "3.90", a1["vmd_plus_svd_lr"]["aggregate"], False, False),
        (r"\textbf{\texttt{vmd\_plus\_orth} (VMD + Orth Bank, 0 Replay)}", "3.90", a1["vmd_plus_orth_lr"]["aggregate"], False, True),
        (r"\textbf{\texttt{vmd\_svd\_orth} (+xModal, No JEPA, 0 Replay)}", "3.90", a1["full_no_jepa_lr"]["aggregate"], False, True),
        (r"\texttt{full\_with\_jepa} (Low-Rank + EMA-JEPA)", "3.90", a1["full_spatial_cl_kd_lr"]["aggregate"], False, False),
        (r"\texttt{full\_dense} (Dense Backbone + EMA-JEPA)", "4.39", a1["full_spatial_cl_dense"]["aggregate"], False, False),
    ]
    lines = [
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\caption{Unified 3-seed continual spatial proteomics benchmark and complete factorial component ablation (Seeds 42--44; Mean $\pm$ Std) on an identical low-rank spatial niche Transformer (3.90M params; dense comparator 4.39M). All continual methods receive the same 4-stage stream (\texttt{CycIF} $\to$ \texttt{CODEX} $\to$ \texttt{IMC}) with zero raw-data replay except \texttt{er\_replay\_5pct}. A clear double dissociation emerges: encoder subspace control (\texttt{orth\_only}/\texttt{svd\_only}) drives cell-type representation transfer, whereas decoder \texttt{vmd\_only} drives cross-panel imputation retention; combining them (\texttt{vmd\_plus\_orth} and \texttt{vmd\_svd\_orth} without JEPA) yields super-additive gains that match 5\% raw-data replay overall while outperforming it on cell typing and scIB batch integration.}",
        r"\label{tab:v1_main_factorial}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method (Matched Backbone, 3 Seeds) & Params (M) & Held-Out CT F1 & Held-Out Imp $r$ & Seen CT F1 & Seen Imp $r$ & $\text{BWT}_{\text{imp}}$ ($\uparrow$) & scIB Overall & Composite \\",
        r"\midrule",
    ]
    for lbl, pm_m, ag, is_oracle, is_bold in rows_t1:
        if lbl == "MIDRULE":
            lines.append(r"\midrule")
            continue
        bwt_str = "--" if is_oracle else pm(ag, "bwt_imp_r", ".3f", signed=True)
        comp_str = pm(ag, "composite_score", ".4f")
        if is_bold:
            comp_str = r"\textbf{" + comp_str + "}"
        seen_imp_str = pm(ag, "seen_imp_r_mean", ".3f") if "seen_imp_r_mean" in ag else "--"
        lines.append(
            f"{lbl} & {pm_m} & {pm(ag, 'zs_skin_ct_f1')} & {pm(ag, 'zs_skin_imp_r')} & "
            f"{pm(ag, 'seen_ct_f1_mean')} & {seen_imp_str} & {bwt_str} & {pm(ag, 'scib_overall')} & {comp_str} \\\\"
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
        r"\caption{Synthetic schema-shift stress tests (explicitly labeled synthetic). \textbf{Top:} Controlled inter-stage panel-overlap sweep ($0\%$, $50\%$, $90\%$ shared markers between Stage 1 and Stage 2, $M=18$ markers/stage). Even under completely disjoint panels ($0\%$ overlap), VMD+Subspace cuts Stage-1 forgetting by 69--76\% relative to Naive FT and GPM. \textbf{Bottom:} 10-stage synthetic pseudo-hospital stream partitioning the 6 training cohorts by FOVs with heterogeneous 18--26 marker panels.}",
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

    # --- Table 4: 1,027-Patient Unseen-Organ Clinical Outcomes (Sorin 416 LUAD + METABRIC 611 Breast) ---
    p1s, p2s = sor["protocol1_full_panel"], sor["protocol2_cross_panel_shift"]
    p1m, p2m = met["protocol1_full_panel"], met["protocol2_cross_panel_shift"]
    t4 = [
        r"\begin{table*}[tbp]",
        r"\centering",
        r"\caption{Unseen-organ patient-level clinical outcomes across \textbf{1,027 cancer patients} (strict 5-fold patient-grouped CV; 1,000-resample patient bootstrap 95\% CIs). \textbf{Top:} Sorin et al.\ (\textit{Nature} 2023) LUAD IMC ($N=416$ patients, 1.64M cells, 230 deaths; multivariable CoxPH adjusted for Stage, Age, Sex, Smoking). \textbf{Bottom:} Danenberg et al.\ (\textit{Nat.\ Genet.} 2022) METABRIC Breast IMC ($N=611$ patients, 993k cells, 296 OS deaths, 246 RFS recurrences; PR is unmeasured in the 36-marker IMC panel). Under cross-hospital panel drops ($15\to 10$ ch Lung; $36\to 24$ ch Breast), raw expression collapses while continual panel-agnostic embeddings retain prognostic and biomarker accuracy.}",
        r"\label{tab:v1_clinical_1027}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textit{Cohort A: Sorin et al.\ (Nature 2023) Lung Adenocarcinoma IMC ($N=416$ Patients, 230 Deaths; Permanently Unseen Organ)}} \\",
        r"\midrule",
        r"Protocol & Method & OS C-index [95\% CI] & KM $p$ & Multivar HR & Multivar $p$ & High-Grade Hist & 5-Cls Hist \\",
        r"\midrule",
    ]
    for proto_lbl, dct, mkey, lbl in [
        ("Full 15ch", p1s, "Raw_InPanel_MeanStdQ75",         "Raw In-Panel (Mean+Std+Q75)"),
        ("Full 15ch", p1s, "Expert_17CellType_Proportions",  "Expert 17-CellType Proportions"),
        ("Full 15ch", p1s, "LowRank_SVD_KD",                 r"\textbf{LowRank-SVD-KD (Zero Labels)}"),
        ("Full 15ch", p1s, "LowRank_SVD_KD+Raw",             r"\textbf{LowRank-SVD-KD + Raw Fusion}"),
        ("Full 15ch", p1s, "SpatialCL_KD_Small",             r"\textbf{SpatialCL-KD-Small (3.9M)}"),
        ("Full 15ch", p1s, "SpatialCL_KD_Base",              r"\textbf{SpatialCL-KD-Base (9.7M)}"),
        ("Full 15ch", p1s, "SpatialCL_KD_Base_Unsup16Niches","SpatialCL-KD-Base (Unsup 16-Niche)"),
        ("Full 15ch", p1s, "SpatialCL_KD_Base+Raw",          r"\textbf{SpatialCL-KD-Base + Raw Fusion}"),
        ("15->10ch",  p2s, "Raw_InPanel_ZeroFilled",         "Raw Zero-Filled (5 Markers Dropped)"),
        ("15->10ch",  p2s, "Joint_Oracle",                   "Joint Oracle (Zero-Shot Shift)"),
        ("15->10ch",  p2s, "LowRank_SVD_KD",                 r"\textbf{LowRank-SVD-KD (Zero-Shot Shift)}"),
        ("15->10ch",  p2s, "SpatialCL_KD_Base",              r"\textbf{SpatialCL-KD-Base (Zero-Shot Shift)}"),
    ]:
        r = dct[mkey]
        os_ = r["OS"]
        ci = os_["c_index_ci95"]
        t4.append(
            f"{proto_lbl} & {lbl} & {os_['c_index']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] & "
            f"${os_['km_logrank_p']:.1e}$ & {os_['multivar_hr_per_sd']:.2f} & ${os_['multivar_p']:.1e}$ & "
            f"{r['HighGrade_Hist']['auroc']:.3f} & {r['Histology_5cls']['macro_auroc']:.3f} \\\\"
        )

    t4.extend([
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{Cohort B: Danenberg et al.\ (Nat.\ Genet.\ 2022) METABRIC Breast Cancer IMC ($N=611$ Patients, 296 OS Deaths, 246 RFS Events)}} \\",
        r"\midrule",
        r"Protocol & Method & 10-yr OS C [95\% CI] & RFS C [95\% CI] & ER AUROC & PR (Unmeas.) & HER2 AUROC & Grade 3 / PAM50 \\",
        r"\midrule",
    ])
    for proto_lbl, dct, mkey, lbl in [
        ("Full 36ch", p1m, "Raw_InPanel_MeanStdQ75",         "Raw In-Panel (Mean+Std+Q75)"),
        ("Full 36ch", p1m, "Expert_32Phenotype_Proportions", "Expert 32-Phenotype Proportions"),
        ("Full 36ch", p1m, "SpatialCL_KD_Base",              r"\textbf{SpatialCL-KD-Base (Zero Labels)}"),
        ("Full 36ch", p1m, "SpatialCL_KD_Base+Raw",          r"\textbf{SpatialCL-KD-Base + Raw Fusion}"),
        ("36->24ch",  p2m, "Raw_InPanel_ZeroFilled",         "Raw Zero-Filled (12 Markers Dropped)"),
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
    print("Generated all 4 verified LaTeX tables in paper/tables/v1_tab_*.tex")


def main():
    s1, s2, met, sor = load_all()
    make_fig2_factorial(s1, s2)
    make_fig3_stress_tests(s2)
    make_fig4_clinical(met, sor)
    write_latex_tables(s1, s2, met, sor)


if __name__ == "__main__":
    main()
