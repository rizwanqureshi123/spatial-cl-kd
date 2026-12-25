# SpatialCL-KD: Virtual-Marker Distillation and Subspace Preservation Enable Zero-Replay Continual Learning Across Shifting Spatial Proteomics Panels

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Model Card](https://img.shields.io/badge/HuggingFace-Model%20Card-FFD21E.svg)](MODEL_CARD.md)

**SpatialCL-KD** is a compact (**3.90M parameters**, single-GPU) **panel-agnostic continual representation learner for single-cell spatial proteomics** trained sequentially across shifting multi-organ antibody panels (**CycIF → CODEX → IMC**, plus zero-shot transfer to **MIBI-TOF**) with **zero raw-data replay**.

Unlike static offline harmonizers or fixed-panel classifiers—which require pooling raw hospital matrices or break when antibody schemas change—**SpatialCL-KD** pairs two distinct, complementary mechanisms:

1. **Encoder-Side Subspace Preservation (`Orth` / `SVD`):** Anchors cell-type representation geometry inside an orthonormal historical subspace bank (`U_hist`) or top-$r$ teacher singular basis while leaving orthogonal directions plastic for new platforms.
2. **Decoder-Side Virtual-Marker Distillation (`VMD`):** Retains **zero prior patient cells** (only a ~350 KB bank of frozen 640-d ESM-2 marker vectors) and queries the frozen prior checkpoint on *absent historical proteins* over current cells—preventing cross-panel imputation collapse.

![SpatialCL-KD Architecture Overview](paper/figures/fig0_architecture_overview.png)

---

## Verified v1.1.0 Highlights

### 1. 5-Seed Matched-Backbone Factorial Double Dissociation (`CycIF → CODEX → IMC`, 7 Multi-Organ Cohorts)

All methods share the identical `3.90M` low-rank Spatial Niche Transformer (`Seeds 42–46`, $n=5$ for all 12 headline configs; $n=3$ for secondary JEPA/dense ablations):

| Method (Matched Backbone) | Seeds | Params (M) | Held-Out CT F1 | Held-Out Imp *r* | Seen CT F1 | BWT Imp *r* *(↑)* | scIB Overall | Composite |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `joint_oracle` *(12 ep offline upper bound)* | 5 | 3.90 | 0.403 ± 0.027 | 0.524 ± 0.020 | 0.595 ± 0.015 | — | 0.547 ± 0.004 | 0.5837 ± 0.0112 |
| `naive_ft` *(lower bound)* | 5 | 3.90 | 0.284 ± 0.024 | 0.203 ± 0.069 | 0.471 ± 0.020 | -0.439 ± 0.021 | 0.519 ± 0.005 | 0.3143 ± 0.0192 |
| `ewc` *(diagonal Fisher)* | 5 | 3.90 | 0.303 ± 0.021 | 0.223 ± 0.078 | 0.464 ± 0.011 | -0.403 ± 0.017 | 0.513 ± 0.009 | 0.3319 ± 0.0168 |
| `gpm` *(Gradient Projection Memory)* | 5 | 3.90 | 0.314 ± 0.017 | 0.255 ± 0.055 | 0.525 ± 0.005 | -0.358 ± 0.010 | 0.526 ± 0.009 | 0.3715 ± 0.0066 |
| `lwf` *(Full-Rank Feature KD)* | 5 | 3.90 | 0.348 ± 0.021 | 0.230 ± 0.019 | 0.525 ± 0.016 | -0.354 ± 0.007 | 0.511 ± 0.008 | 0.3722 ± 0.0123 |
| `adapter_cl` *(Frozen Backbone + Adapters)* | 5 | 3.93 | 0.414 ± 0.025 | 0.233 ± 0.017 | 0.552 ± 0.021 | -0.039 ± 0.003 | 0.526 ± 0.012 | 0.4490 ± 0.0139 |
| `er_replay_5pct` *(5% Raw-Data Replay)* | 5 | 3.90 | 0.281 ± 0.020 | 0.520 ± 0.014 | 0.476 ± 0.008 | -0.053 ± 0.012 | 0.470 ± 0.004 | 0.4820 ± 0.0054 |
| `vmd_only` *(Decoder VMD only)* | 5 | 3.90 | 0.280 ± 0.029 | 0.430 ± 0.004 | 0.430 ± 0.006 | -0.283 ± 0.018 | 0.509 ± 0.006 | 0.3944 ± 0.0148 |
| `svd_only` *(Encoder SVD only)* | 5 | 3.90 | 0.408 ± 0.009 | 0.246 ± 0.032 | 0.562 ± 0.008 | -0.332 ± 0.024 | 0.535 ± 0.008 | 0.4043 ± 0.0098 |
| `orth_only` *(Encoder Orth Bank only)* | 5 | 3.90 | 0.428 ± 0.009 | 0.293 ± 0.015 | 0.573 ± 0.006 | -0.337 ± 0.006 | 0.533 ± 0.001 | 0.4243 ± 0.0047 |
| **`vmd_plus_orth` (Zero-Replay Best)** | **5** | **3.90** | **0.438 ± 0.015** | **0.442 ± 0.024** | 0.570 ± 0.014 | **-0.205 ± 0.008** | **0.527 ± 0.003** | **0.4937 ± 0.0117** |
| **`vmd_svd_orth` (+xModal, No JEPA)** | **5** | **3.90** | 0.417 ± 0.026 | **0.464 ± 0.009** | **0.578 ± 0.008** | -0.214 ± 0.014 | **0.533 ± 0.006** | **0.4882 ± 0.0077** |

- **Double dissociation:** `orth_only`/`svd_only` protects cell-type geometry (`0.428` F1) but forgets imputation (`BWT -0.337`); `vmd_only` protects imputation (`r = 0.430`) but loses cell-type geometry (`0.280` F1); combining them (`vmd_plus_orth`, `0.4937`) is super-additive and **outperforms 5% raw Experience Replay (`0.4820`)** and **Adapter CL (`0.4490`)** with zero stored cells.
- **Honest ESM-2 boundary (10-protein holdout):** Frozen ESM-2 improves cross-organ transfer of proteins observed in earlier stages (`r = 0.373` vs. `0.278` random, `0.243` learned ID), but ties co-expression baselines (`r ≈ 0.26–0.27`) on genuinely never-seen proteins (0 training observations).

![5-Seed Factorial Double Dissociation](paper/figures/v1_fig2_factorial_dissociation.png)

### 2. Unseen-Organ Clinical Outcomes Across 1,027 Cancer Patients (5-Fold Patient-Grouped CV)

- **Sorin et al. (*Nature* 2023) LUAD IMC ($N=416$ unseen lung patients, 1.64M cells, 230 deaths):** Frozen continual embeddings beat both raw expression (`OS C=0.555`, multivar `p=0.31` n.s.) and manual 17-cell-type proportions (`OS C=0.586`, `p=0.011`), reaching **`OS C=0.592–0.597`** (multivariable Cox **`HR=1.29, p=2.1e-4`** adjusted for stage, age, sex, smoking), and even unsupervised 16-niche cluster fractions reach independent significance (`p=0.036`).
- **Danenberg et al. (*Nat. Genet.* 2022) METABRIC Breast IMC ($N=611$ patients, 993k cells, 296 OS deaths, 246 RFS events):** `SpatialCL-KD-Base` improves RFS (`0.588` vs. `0.574` Raw) and unmeasured PR (`+Raw 0.683` vs. `0.678`).
- **Cross-Hospital Mismatched-Panel Shift (`36→24` ch Breast; `15→10` ch Lung):** Zero-filled raw expression collapses to chance on METABRIC RFS (`0.489`) and LUAD OS (`0.536`, `p=0.49`), whereas frozen continual embeddings gain **`+0.072` RFS (`0.561`)**, **`+0.081` unmeasured PR (`0.637`)**, **`+0.057` ER (`0.732`)**, and **`+0.036` LUAD OS (`0.572, p=8.1e-3`)**.

![Clinical Outcomes Across 1,027 Cancer Patients](paper/figures/v1_fig4_clinical_outcomes_1027pts.png)

### 3. 4th Unseen Platform (`MIBI-TOF`) & Cross-Modality Boundary (`Xenium → CosMx → MERSCOPE` vs. `Novae`)

- **MIBI-TOF Colorectal Carcinoma (*Nat. Biotechnol.* 2021, $N=3{,}309$, LODO CV):** Under a `36→24`-marker drop, raw in-panel expression crashes `-80%` (`0.586 → 0.119`), whereas continual checkpoints retain `+64%–77%` higher shift F1 (`0.194–0.210`) and `SpatialCL-KD-Base` achieves the highest ESM-2 masked imputation (`r = 0.278` vs. Oracle `0.256`, Naive FT `0.205`).
- **Domain 2 Targeted Spatial Transcriptomics (`Xenium Brain → Kidney → CosMx Liver → MERSCOPE Ovary`; held-out `Melanoma`; 350 genes, Jaccard `0.000–0.046`):** Reveals the exact mechanistic regime boundary — ungated VMD degrades (`0.480` vs. Naive FT `0.523`) when cross-organ gene overlap collapses to 0–4 shared genes, whereas teacher-free subspace protection (**`GPM` `0.562`**, **`Orth` `0.532`**) stays robust and matches 30M-cell pretrained **`Novae`** on cross-platform scIB (`0.554` vs. `0.546`).

![MIBI-TOF and Spatial Transcriptomics Generalization](paper/figures/v1_fig5_generalization_mibitof_and_st.png)

---

## Repository Structure

```text
spatial-kd-fm/
├── src/spatial_kd/
│   ├── api.py                   # Public SpatialCLKDPipeline inference API
│   ├── data/marker_vocab.py     # Canonical marker harmonization + ESM-2 loader (144 proteins)
│   ├── distillation/losses.py   # Truncated-SVD Subspace KD, Cross-Modal ESM-2, Feature KD
│   ├── models/low_rank.py       # LowRankLinear (W = B A) + truncated-SVD weight initializer
│   └── single_cell/
│       ├── data.py              # Pre-sharded single-cell spatial k-NN niche loader
│       ├── model.py             # SpatialCLKDModel (2D relative spatial niche Transformer + query decoder)
│       └── continual.py         # Continual VMD, Orth Bank, SVD, EWC, GPM, Adapter CL, ER & scIB evaluator
├── scripts/
│   ├── run_sprint1_audit.py                # 5-seed factorial ablation, converged oracle & 10-protein holdout
│   ├── run_sprint2_stress_and_baselines.py # MAPS MLP, Adapter CL, 0/50/90% overlap sweep & 10-stage stream
│   ├── prepare_metabric_clinical.py        # METABRIC 611-patient breast IMC niche preparation
│   ├── run_metabric_clinical_benchmark.py  # METABRIC OS/RFS/ER/PR/HER2/Grade/PAM50 + 36->24ch shift
│   ├── prepare_sorin_luad_single_cell.py   # Sorin 416-patient LUAD IMC single-cell mask extraction
│   ├── run_sorin_clinical_benchmark.py     # Sorin OS/Prog/Histology multivariable Cox + 15->10ch shift
│   ├── eval_mibitof_4th_platform.py        # Hartmann 2021 MIBI-TOF 4th unseen platform evaluation
│   ├── run_domain2_st_benchmark.py         # Domain 2 Xenium/CosMx/MERSCOPE + Novae home-turf benchmark
│   └── generate_v1_figures_and_tables.py   # Deterministic JSON -> 300-DPI figures & LaTeX tables
├── paper/                       # LaTeX manuscript (main.tex, references.bib, verified tables, figures, v1_results/)
├── MD_ANDERSON_PROTOCOL.md      # External collaborator validation & checkpoint download protocol
├── MODEL_CARD.md                # Model card
├── CITATION.cff                 # GitHub citation metadata
└── LICENSE                      # MIT License
```

---

## Citation

```bibtex
@misc{qureshi2026spatialclkd,
  title  = {Virtual-Marker Distillation and Subspace Preservation Enable Zero-Replay Continual Learning Across Shifting Spatial Proteomics Panels},
  author = {Qureshi, Rizwan},
  year   = {2026},
  note   = {Preprint and open-source release v1.1.0},
  url    = {https://github.com/rizwanqureshi123/spatial-cl-kd}
}
```
