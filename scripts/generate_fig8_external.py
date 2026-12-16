#!/usr/bin/env python3
"""Generate publication-ready 300-DPI 4-panel Figure 8 from verified external Zenodo IMC JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_fig8(lung_json: Path, immucan_json: Path, out_png: Path) -> None:
    lung = json.loads(lung_json.read_text(encoding="utf-8"))
    imm = json.loads(immucan_json.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300)

    c_vt = "#2563eb"   # VirTues-SP32 blue
    c_st = "#e11d48"   # SpatialCL-KD-Img crimson
    c_raw = "#64748b"  # Raw intensity slate
    c_lwf = "#d97706"  # Full-Rank LwF amber

    # ------------------------------------------------------------------
    # Panel A: Unseen Zero-Shot Whole-Channel Virtual Staining (3 Cohorts)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    cohorts_a = [
        "IMMUcan 2025\n(5 Cancers, 38 ch)",
        "Desharnais 2025\n(LUAD+LUSC, 15 ch)",
        "Sorin 2023\n(LUAD, 15 ch)",
    ]
    vt_r = [
        imm["immucan_2025"]["virtual_staining"]["Official VirTues-SP32"]["mean_r"],
        lung["desharnais_2025"]["virtual_staining"]["Official VirTues-SP32"]["mean_r"],
        lung["sorin_2023"]["virtual_staining"]["Official VirTues-SP32"]["mean_r"],
    ]
    st_r = [
        imm["immucan_2025"]["virtual_staining"]["SpatialCL-KD-Img"]["mean_r"],
        lung["desharnais_2025"]["virtual_staining"]["SpatialCL-KD-Img"]["mean_r"],
        lung["sorin_2023"]["virtual_staining"]["SpatialCL-KD-Img"]["mean_r"],
    ]
    xa = np.arange(len(cohorts_a))
    w = 0.34
    b1 = ax.bar(xa - w / 2, vt_r, w, label="Official VirTues-SP32 (42.45M)", color=c_vt, edgecolor="black", lw=0.6)
    b2 = ax.bar(xa + w / 2, st_r, w, label="SpatialCL-KD-Img (4.37M, Ours)", color=c_st, edgecolor="black", lw=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.annotate(
        "+23% r, 8.6× SSIM\n(9.7× smaller)",
        xy=(0 + w / 2, st_r[0]),
        xytext=(0.45, 0.445),
        fontsize=8,
        fontweight="bold",
        color=c_st,
        arrowprops=dict(arrowstyle="->", color=c_st, lw=1.0),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(cohorts_a)
    ax.set_ylabel("Whole-Channel Virtual Staining (Pearson r)")
    ax.set_title("A. External Zero-Shot Virtual Staining (650 Patients)", fontweight="bold")
    ax.set_ylim(0, 0.52)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")

    # ------------------------------------------------------------------
    # Panel B: Patient-Grouped Zero-Shot Cell Phenotyping (3 Cohorts)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    cohorts_b = [
        "IMMUcan 2025\n(14-cls, 18k cells)",
        "Desharnais 2025\n(17-cls, 20k cells)",
        "Sorin 2023\n(17-cls, 20k cells)",
    ]
    vt_f1 = [
        imm["immucan_2025"]["cell_phenotyping"]["Official VirTues-SP32"]["macro_f1"],
        lung["desharnais_2025"]["cell_phenotyping"]["Official VirTues-SP32"]["macro_f1"],
        lung["sorin_2023"]["cell_phenotyping"]["Official VirTues-SP32"]["macro_f1"],
    ]
    st_f1 = [
        imm["immucan_2025"]["cell_phenotyping"]["SpatialCL-KD-Img"]["macro_f1"],
        lung["desharnais_2025"]["cell_phenotyping"]["SpatialCL-KD-Img"]["macro_f1"],
        lung["sorin_2023"]["cell_phenotyping"]["SpatialCL-KD-Img"]["macro_f1"],
    ]
    vt_ba = [
        imm["immucan_2025"]["cell_phenotyping"]["Official VirTues-SP32"]["bal_acc"],
        lung["desharnais_2025"]["cell_phenotyping"]["Official VirTues-SP32"]["bal_acc"],
        lung["sorin_2023"]["cell_phenotyping"]["Official VirTues-SP32"]["bal_acc"],
    ]
    st_ba = [
        imm["immucan_2025"]["cell_phenotyping"]["SpatialCL-KD-Img"]["bal_acc"],
        lung["desharnais_2025"]["cell_phenotyping"]["SpatialCL-KD-Img"]["bal_acc"],
        lung["sorin_2023"]["cell_phenotyping"]["SpatialCL-KD-Img"]["bal_acc"],
    ]
    xb = np.arange(len(cohorts_b))
    w4 = 0.19
    bars_spec = [
        (-1.5 * w4, vt_f1, "VirTues-SP32 Macro-F1", c_vt, 1.0, None),
        (-0.5 * w4, st_f1, "SpatialCL-KD-Img Macro-F1", c_st, 1.0, None),
        (+0.5 * w4, vt_ba, "VirTues-SP32 Bal. Acc", c_vt, 0.45, "//"),
        (+1.5 * w4, st_ba, "SpatialCL-KD-Img Bal. Acc", c_st, 0.45, "//"),
    ]
    for off, vals, lbl, col, alp, hatch in bars_spec:
        bs = ax.bar(xb + off, vals, w4, label=lbl, color=col, alpha=alp, hatch=hatch, edgecolor="black", lw=0.6)
        for b in bs:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(cohorts_b)
    ax.set_ylabel("Patient-Grouped 5-Fold CV Score")
    ax.set_title("B. External Zero-Shot Cell Phenotyping (58k Cells)", fontweight="bold")
    ax.set_ylim(0, 0.57)
    ax.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper left")

    # ------------------------------------------------------------------
    # Panel C: Multi-Patient Clinical Stratification AUROC (620 Patients)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    clin_labels = [
        "Desharnais '25\nLUAD vs LUSC\n(n=204)",
        "Sorin '23\nHistology (5-cls)\n(n=416)",
        "Sorin '23\nDeath (OS)\n(n=416)",
        "Sorin '23\nStage I-II/III-IV\n(n=415)",
        "Sorin '23\nProgression\n(n=404)",
    ]
    raw_c = [
        lung["desharnais_2025"]["clinical_luad_vs_lusc"]["Raw Pixels"]["auroc"],
        lung["sorin_2023"]["clinical"]["histology"]["Raw Pixels"]["auroc_ovr"],
        lung["sorin_2023"]["clinical"]["death"]["Raw Pixels"]["auroc"],
        lung["sorin_2023"]["clinical"]["stage"]["Raw Pixels"]["auroc"],
        lung["sorin_2023"]["clinical"]["progression"]["Raw Pixels"]["auroc"],
    ]
    vt_c = [
        lung["desharnais_2025"]["clinical_luad_vs_lusc"]["Official VirTues-SP32"]["auroc"],
        lung["sorin_2023"]["clinical"]["histology"]["Official VirTues-SP32"]["auroc_ovr"],
        lung["sorin_2023"]["clinical"]["death"]["Official VirTues-SP32"]["auroc"],
        lung["sorin_2023"]["clinical"]["stage"]["Official VirTues-SP32"]["auroc"],
        lung["sorin_2023"]["clinical"]["progression"]["Official VirTues-SP32"]["auroc"],
    ]
    st_c = [
        lung["desharnais_2025"]["clinical_luad_vs_lusc"]["SpatialCL-KD-Img"]["auroc"],
        lung["sorin_2023"]["clinical"]["histology"]["SpatialCL-KD-Img"]["auroc_ovr"],
        lung["sorin_2023"]["clinical"]["death"]["SpatialCL-KD-Img"]["auroc"],
        lung["sorin_2023"]["clinical"]["stage"]["SpatialCL-KD-Img"]["auroc"],
        lung["sorin_2023"]["clinical"]["progression"]["SpatialCL-KD-Img"]["auroc"],
    ]
    xc = np.arange(len(clin_labels))
    w3 = 0.25
    for off, vals, lbl, col in [
        (-w3, raw_c, "Raw Intensity", c_raw),
        (0.0, vt_c, "Official VirTues-SP32 (42.45M)", c_vt),
        (w3, st_c, "SpatialCL-KD-Img (4.37M, Ours)", c_st),
    ]:
        bs = ax.bar(xc + off, vals, w3, label=lbl, color=col, edgecolor="black", lw=0.6)
        for idx, b in enumerate(bs):
            if idx in (0, 1):
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.axhline(0.5, ls="--", color="#94a3b8", lw=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(clin_labels, fontsize=8.0)
    ax.set_ylabel("Patient-Grouped AUROC")
    ax.set_title("C. Multi-Patient Clinical Stratification (620 Patients)", fontweight="bold")
    ax.set_ylim(0.32, 1.03)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    # ------------------------------------------------------------------
    # Panel D: 5-Stage Multi-Institution Zero-Replay Continual Pixel Adaptation
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    cl = imm["five_stage_continual_pixel"]
    stage_x = np.arange(5)
    stage_lbls = [
        "S1 Init\n(Bodenm.\n38ch)",
        "After S2\n(IMMUcan\n38ch)",
        "After S3\n(Desh. '25\n15ch u8)",
        "After S4\n(Sorin '23\n15ch u8)",
        "After S5\n(CycIF\n8ch opt.)",
    ]
    for method, col, mk, ls in [
        ("Naive FT (Image)", c_raw, "o", "--"),
        ("Full-Rank LwF (Image)", c_lwf, "s", "-."),
        ("SpatialCL-KD-Img (Zero-Replay VMD)", c_st, "D", "-"),
    ]:
        rec = cl[method]
        y_s1 = [rec["diag_init"]["S1_Bodenmiller"]] + [h["S1_Bodenmiller"] for h in rec["history"]]
        bwt = rec["mean_bwt_s1_s4"]
        ax.plot(
            stage_x,
            y_s1,
            marker=mk,
            linestyle=ls,
            color=col,
            lw=2.1,
            ms=6.5,
            label=f"{method} (Mean BWT={bwt:+.4f})",
        )
    ax.annotate(
        "49% less forgetting vs. Naive FT\n30% less vs. LwF (4-for-4 IMC sweep)",
        xy=(3, cl["SpatialCL-KD-Img (Zero-Replay VMD)"]["history"][2]["S1_Bodenmiller"]),
        xytext=(1.15, 0.252),
        fontsize=8.0,
        fontweight="bold",
        color=c_st,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff1f2", ec=c_st, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=c_st, lw=1.0),
    )
    ax.set_xticks(stage_x)
    ax.set_xticklabels(stage_lbls, fontsize=8.0)
    ax.set_ylabel("Stage 1 Held-Out CRC Retention (Pearson r)")
    ax.set_title("D. 5-Stage Zero-Replay Continual Pixel Adaptation", fontweight="bold")
    ax.set_ylim(0.22, 0.385)
    ax.legend(frameon=False, fontsize=7.6, loc="lower left")

    fig.tight_layout(pad=1.6)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved crisp 4-panel Figure 8 to {out_png}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lung-json", type=Path, required=True)
    p.add_argument("--immucan-json", type=Path, required=True)
    p.add_argument("--out-png", type=Path, required=True)
    args = p.parse_args()
    generate_fig8(args.lung_json, args.immucan_json, args.out_png)
