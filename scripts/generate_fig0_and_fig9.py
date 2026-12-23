#!/usr/bin/env python3
"""Generate publication-grade 300-DPI Figure 1 (Method Schematic) and Figure 9 (Robustness Ablations)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def _box(ax, x, y, w, h, text, fc="#ffffff", ec="#1e293b", lw=1.2, fontsize=8.4, bold_title=None, title_color="#0f172a"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(rect)
    if bold_title:
        ax.text(x + w / 2, y + h * 0.72, bold_title, ha="center", va="center",
                fontsize=fontsize + 0.4, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, text, ha="center", va="center",
                fontsize=fontsize - 0.5, color="#334155", linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, color="#0f172a", linespacing=1.25)


def _arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.4, style="->"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=2, shrinkB=2),
    )


def generate_fig0_architecture(out_png: Path) -> None:
    """Create clean publication-grade SpatialCL-KD Method & Architecture Overview schematic."""
    fig, ax = plt.subplots(figsize=(14.0, 6.2), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Title banner
    ax.text(
        0.50, 0.965,
        "SpatialCL-KD: Privacy-Preserving Continual Low-Rank Knowledge Distillation for Pan-Cancer Spatial Proteomics",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0f172a",
    )

    # ------------------------------------------------------------------
    # Column 1: Panel-Incremental Hospital Arrival Stream (Zero Replay)
    # ------------------------------------------------------------------
    bg1 = patches.FancyBboxPatch((0.01, 0.06), 0.215, 0.85, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#f8fafc", ec="#cbd5e1", lw=1.0, ls="--")
    ax.add_patch(bg1)
    ax.text(0.117, 0.885, "1. Sequential Hospital Stream", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#0f172a")
    ax.text(0.117, 0.848, "(Mismatched Panels, 0 Raw Replay)", ha="center", va="center",
            fontsize=7.6, style="italic", color="#64748b")

    stages = [
        (0.71, "Stage 1: CycIF CRC", "23 markers | Optical", "#dbeafe", "#2563eb"),
        (0.55, "Stage 2: CycIF Glioma", "33 markers | Organ Shift", "#dbeafe", "#2563eb"),
        (0.39, "Stage 3: CODEX Int./Brain", "45–55 markers | Platform Shift", "#e0e7ff", "#4f46e5"),
        (0.23, "Stage 4: IMC Blad./Breast", "37–38 markers | Mass Cyt.", "#fce7f3", "#db2777"),
    ]
    for y, title, sub, fc, ec in stages:
        _box(ax, 0.025, y, 0.185, 0.11, sub, fc=fc, ec=ec, lw=1.1, fontsize=8.0, bold_title=title)
    for y_top in (0.71, 0.55, 0.39):
        _arrow(ax, 0.117, y_top, 0.117, y_top - 0.048, color="#475569", lw=1.2)

    _box(
        ax, 0.025, 0.085, 0.185, 0.105,
        "136 UniProt Proteins (640-d)\nStored Bank: ~300 KB (0 cells)",
        fc="#fef3c7", ec="#d97706", lw=1.2, fontsize=7.8,
        bold_title="Frozen ESM-2 Marker Bank", title_color="#92400e",
    )

    # ------------------------------------------------------------------
    # Column 2: Panel-Agnostic Dual-Scale Low-Rank Backbones
    # ------------------------------------------------------------------
    bg2 = patches.FancyBboxPatch((0.25, 0.06), 0.255, 0.85, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#f8fafc", ec="#cbd5e1", lw=1.0, ls="--")
    ax.add_patch(bg2)
    ax.text(0.377, 0.885, "2. Panel-Agnostic Low-Rank Encoders", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#0f172a")
    ax.text(0.377, 0.848, "(Factorized W = BA, <2.1 GB VRAM)", ha="center", va="center",
            fontsize=7.6, style="italic", color="#64748b")

    _box(
        ax, 0.268, 0.62, 0.22, 0.19,
        "Single-Cell Spatial Niche ViT\n• k-NN (K=24) + 2D relative bias\n• ESM-2 marker gating (any panel)\n• 3.90M (Small) / 9.73M (Base)",
        fc="#eff6ff", ec="#2563eb", lw=1.3, fontsize=7.9,
        bold_title="SpatialCL-KD (Single-Cell .h5ad)", title_color="#1d4ed8",
    )
    _box(
        ax, 0.268, 0.38, 0.22, 0.19,
        "Raw Multiplex Pixel ViT\n• Shared Conv stem + ESM-2 FiLM\n• 4-head channel pool (16×16)\n• 4.37M (9.7× smaller vs VirTues)",
        fc="#fdf2f8", ec="#e11d48", lw=1.3, fontsize=7.9,
        bold_title="SpatialCL-KD-Img (Raw OME-TIFF)", title_color="#be123c",
    )
    _box(
        ax, 0.268, 0.10, 0.22, 0.22,
        "25% Whole-Channel Masking\nQuery Decoder f(z_cell, z_niche, e_m)\nPredicts unmeasured proteins\nzero-shot via ESM-2 embeddings",
        fc="#ecfdf5", ec="#059669", lw=1.3, fontsize=7.9,
        bold_title="Whole-Channel ESM-2 Decoder", title_color="#047857",
    )

    _arrow(ax, 0.212, 0.65, 0.266, 0.70, color="#2563eb")
    _arrow(ax, 0.212, 0.45, 0.266, 0.47, color="#e11d48")
    _arrow(ax, 0.212, 0.135, 0.266, 0.18, color="#d97706")
    _arrow(ax, 0.377, 0.618, 0.377, 0.573, color="#64748b", style="<->")
    _arrow(ax, 0.377, 0.378, 0.377, 0.323, color="#059669")

    # ------------------------------------------------------------------
    # Column 3: Continual Low-Rank KD + Zero-Replay VMD (Core Novelty)
    # ------------------------------------------------------------------
    bg3 = patches.FancyBboxPatch((0.53, 0.06), 0.255, 0.85, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#fff1f2", ec="#fda4af", lw=1.2)
    ax.add_patch(bg3)
    ax.text(0.657, 0.885, "3. Continual Low-Rank KD Engine", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#9f1239")
    ax.text(0.657, 0.848, "(Frozen Prev. Stage M_{t-1} → Current M_t)", ha="center", va="center",
            fontsize=7.6, style="italic", color="#be123c")

    _box(
        ax, 0.548, 0.62, 0.22, 0.19,
        "Top-r SVD of teacher Z_{t-1} ≈ U_r Σ_r V_rᵀ\nDistills biological eigenmodes +\nlow-rank Gram geometry; drops\nhigh-rank platform batch noise",
        fc="#ffffff", ec="#e11d48", lw=1.3, fontsize=7.8,
        bold_title="A. Truncated-SVD Subspace KD", title_color="#be123c",
    )
    _box(
        ax, 0.548, 0.38, 0.22, 0.19,
        "QR-updated orthonormal basis U_hist\nL_orth = || Z_t U_hist - Z_{t-1} U_hist ||²\nProtects prior cohorts while freeing\northogonal capacity for new organs",
        fc="#ffffff", ec="#7c3aed", lw=1.3, fontsize=7.8,
        bold_title="B. Orthogonal Subspace Bank", title_color="#6d28d9",
    )
    _box(
        ax, 0.548, 0.10, 0.22, 0.22,
        "Queries M_{t-1} & M_t on current tissue\nusing UNMEASURED historical ESM-2\nmarkers e_q ∈ E_{<t} \\ P_t\nEliminates cross-panel collapse!",
        fc="#fffbeb", ec="#d97706", lw=1.4, fontsize=7.8,
        bold_title="C. Zero-Replay VMD (0 Cells Stored)", title_color="#b45309",
    )

    _arrow(ax, 0.490, 0.71, 0.546, 0.71, color="#be123c")
    _arrow(ax, 0.490, 0.47, 0.546, 0.47, color="#6d28d9")
    _arrow(ax, 0.490, 0.21, 0.546, 0.21, color="#b45309")

    # ------------------------------------------------------------------
    # Column 4: Zero-Shot Pan-Cancer Capabilities & Verified Gains
    # ------------------------------------------------------------------
    bg4 = patches.FancyBboxPatch((0.805, 0.06), 0.185, 0.85, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#f0fdf4", ec="#86efac", lw=1.1)
    ax.add_patch(bg4)
    ax.text(0.897, 0.885, "4. Verified Capabilities", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#166534")
    ax.text(0.897, 0.848, "(10+ Cohorts, 650+ Pts)", ha="center", va="center",
            fontsize=7.6, style="italic", color="#15803d")

    caps = [
        (0.67, "Anti-Forgetting (All Orders)", "43–58% less forgetting\n(Fwd, Rev, Interleaved)", "#ffffff", "#16a34a"),
        (0.49, "Zero-Shot Virtual Staining", "IMMUcan '25: +23% r, 8.6× SSIM\nIMC Breast LOPO r = 0.666", "#ffffff", "#0284c7"),
        (0.31, "Zero-Shot Phenotyping", "Beats CellCharter 5–0,\nscVI+scArches +20.2 pts", "#ffffff", "#7c3aed"),
        (0.11, "Clinical Stratification", "416-pt Histology: beats VirTues\n204-pt LUAD/LUSC: 0.888 AUC", "#ffffff", "#e11d48"),
    ]
    for y, title, sub, fc, ec in caps:
        _box(ax, 0.818, y, 0.159, 0.145, sub, fc=fc, ec=ec, lw=1.1, fontsize=7.6, bold_title=title, title_color=ec)

    _arrow(ax, 0.770, 0.71, 0.816, 0.74, color="#16a34a")
    _arrow(ax, 0.770, 0.47, 0.816, 0.56, color="#0284c7")
    _arrow(ax, 0.770, 0.21, 0.816, 0.20, color="#e11d48")

    # Bottom unified loss bar
    ax.text(
        0.50, 0.022,
        r"Unified Continual Objective:  $\mathcal{L}_{\mathrm{SpatialCL-KD}} = \mathcal{L}_{\mathrm{imp}} + \lambda_{\mathrm{esm}}\mathcal{L}_{\mathrm{ESM2}} + \lambda_{\mathrm{lr}}\mathcal{L}_{\mathrm{LR-SVD}} + \lambda_{\mathrm{orth}}\mathcal{L}_{\mathrm{orth}} + \lambda_{\mathrm{vmd}}\mathcal{L}_{\mathrm{VMD}} + \lambda_{\mathrm{jepa}}\mathcal{L}_{\mathrm{JEPA}}$",
        ha="center", va="center", fontsize=8.8, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f1f5f9", ec="#94a3b8", lw=0.9),
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 1 schematic to {out_png}")


def generate_fig9_ablations(abl_json: Path, out_png: Path) -> None:
    """Create crisp 3-panel 300-DPI Figure 9 for stage-order, rank-r, and 3-seed pixel ablations."""
    data = json.loads(abl_json.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=300)

    c_naive = "#64748b"
    c_lwf = "#d97706"
    c_ours = "#e11d48"

    # ------------------------------------------------------------------
    # Panel A: Single-Cell Stage-Order Robustness (3 Arrival Orders)
    # ------------------------------------------------------------------
    ax = axes[0]
    orders = ["Forward\n(CycIF→CODEX→IMC)\n3 seeds", "Reversed\n(IMC→CODEX→CycIF)\n3 seeds", "Interleaved\n(CODEX→IMC→CycIF)\nseed 42"]
    rev = data["stage_order_single_cell"]["reversed_imc_to_cycif"]
    inl = data["stage_order_single_cell"]["interleaved_codex_imc_cycif"]

    # Forward values from verified 3-seed Table 2
    naive_bwt = [-0.415, rev["naive_ft"]["bwt_imp_r_mean"], inl["naive_ft"]["bwt_imp_r_mean"]]
    naive_err = [0.017, rev["naive_ft"]["bwt_imp_r_std"], 0.0]
    lwf_bwt = [-0.364, rev["full_rank_kd"]["bwt_imp_r_mean"], inl["full_rank_kd"]["bwt_imp_r_mean"]]
    lwf_err = [0.007, rev["full_rank_kd"]["bwt_imp_r_std"], 0.0]
    ours_bwt = [-0.208, rev["spatial_cl_kd:r32"]["bwt_imp_r_mean"], inl["spatial_cl_kd:r32"]["bwt_imp_r_mean"]]
    ours_err = [0.003, rev["spatial_cl_kd:r32"]["bwt_imp_r_std"], 0.0]

    # Plot positive forgetting magnitude |BWT_imp| (lower = better!) for instant visual clarity
    x = np.arange(3)
    w = 0.25
    for off, vals, errs, lbl, col in [
        (-w, [-v for v in naive_bwt], naive_err, "Naïve FT", c_naive),
        (0.0, [-v for v in lwf_bwt], lwf_err, "Full-Rank LwF", c_lwf),
        (w, [-v for v in ours_bwt], ours_err, "SpatialCL-KD (Ours)", c_ours),
    ]:
        bs = ax.bar(x + off, vals, w, yerr=errs, capsize=3, label=lbl, color=col, edgecolor="black", lw=0.6)
        for b in bs:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(orders, fontsize=8.0)
    ax.set_ylabel("Forgetting Magnitude |BWT_imp| (↓ Lower Better)")
    ax.set_title("A. Arrival-Order Invariance (Single-Cell)", fontweight="bold")
    ax.set_ylim(0, 0.50)
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    # ------------------------------------------------------------------
    # Panel B: SVD Rank-r Sensitivity Sweep (3 Seeds Mean ± Std)
    # ------------------------------------------------------------------
    ax = axes[1]
    rs = [8, 16, 32, 64, 128]
    rk = data["rank_sweep_single_cell"]
    comp_m = [rk[f"r{r}"]["composite_score_mean"] for r in rs]
    comp_s = [rk[f"r{r}"]["composite_score_std"] for r in rs]
    zsf1_m = [rk[f"r{r}"]["zs_skin_ct_f1_mean"] for r in rs]
    zsf1_s = [rk[f"r{r}"]["zs_skin_ct_f1_std"] for r in rs]

    xi = np.arange(len(rs))
    ax.errorbar(xi, comp_m, yerr=comp_s, marker="D", lw=2.2, ms=6.5, capsize=4, color=c_ours, label="SpatialCL-KD Composite")
    ax.errorbar(xi, zsf1_m, yerr=zsf1_s, marker="o", lw=1.8, ms=5.5, capsize=3.5, ls="--", color="#2563eb", label="Zero-Shot Skin F1")
    ax.axhline(0.3733, color=c_lwf, ls=":", lw=1.5, label="Full-Rank LwF Composite (0.373)")
    ax.axhline(0.3323, color=c_naive, ls="-.", lw=1.3, label="Naïve FT Composite (0.332)")
    for i, m in enumerate(comp_m):
        ax.text(i, m + comp_s[i] + 0.006, f"{m:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=c_ours)
    ax.set_xticks(xi)
    ax.set_xticklabels([f"r={r}" for r in rs])
    ax.set_xlabel("Truncated-SVD Distillation Rank r")
    ax.set_ylabel("3-Seed Score (Mean ± Std)")
    ax.set_title("B. Spectral Rank-r Sensitivity (16× Span)", fontweight="bold")
    ax.set_ylim(0.31, 0.515)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # ------------------------------------------------------------------
    # Panel C: 5-Stage Pixel Continual (3-Seed Fwd + Reversed CycIF→IMC)
    # ------------------------------------------------------------------
    ax = axes[2]
    px = data["pixel_5stage_ablations"]
    fwd = px["forward_3seed"]
    revp = px["reversed_order"]

    groups = ["Forward 5-Stage\n(IMC→CycIF, 3 seeds)\np = 0.011 vs LwF/FT", "Reversed 5-Stage\n(CycIF→IMC, 8→38 ch)\n−60% vs FT, −49% vs LwF"]
    n_p = [-fwd["Naive FT (Image)"]["mean_bwt_mean"], -revp["Naive FT (Image)"]["mean_bwt_prev4"]]
    n_pe = [fwd["Naive FT (Image)"]["mean_bwt_std"], 0.0]
    l_p = [-fwd["Full-Rank LwF (Image)"]["mean_bwt_mean"], -revp["Full-Rank LwF (Image)"]["mean_bwt_prev4"]]
    l_pe = [fwd["Full-Rank LwF (Image)"]["mean_bwt_std"], 0.0]
    o_p = [-fwd["SpatialCL-KD-Img (Zero-Replay VMD)"]["mean_bwt_mean"], -revp["SpatialCL-KD-Img (Zero-Replay VMD)"]["mean_bwt_prev4"]]
    o_pe = [fwd["SpatialCL-KD-Img (Zero-Replay VMD)"]["mean_bwt_std"], 0.0]

    xp = np.arange(2)
    for off, vals, errs, lbl, col in [
        (-w, n_p, n_pe, "Naïve FT (Image)", c_naive),
        (0.0, l_p, l_pe, "Full-Rank LwF (Image)", c_lwf),
        (w, o_p, o_pe, "SpatialCL-KD-Img (VMD)", c_ours),
    ]:
        bs = ax.bar(xp + off, vals, w, yerr=errs, capsize=3.5, label=lbl, color=col, edgecolor="black", lw=0.6)
        for b in bs:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.0025, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(groups, fontsize=8.0)
    ax.set_ylabel("Mean Pixel Forgetting |BWT| (↓ Lower Better)")
    ax.set_title("C. 5-Stage Pixel Order & Multi-Seed Check", fontweight="bold")
    ax.set_ylim(0, 0.088)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    fig.tight_layout(pad=1.4)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 9 robustness ablations to {out_png}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--abl-json", type=Path, required=True)
    p.add_argument("--out-fig0", type=Path, required=True)
    p.add_argument("--out-fig9", type=Path, required=True)
    args = p.parse_args()
    generate_fig0_architecture(args.out_fig0)
    generate_fig9_ablations(args.abl_json, args.out_fig9)
