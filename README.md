# SpatialCL-KD: Continual Low-Rank Knowledge Distillation for Pan-Cancer Spatial Proteomics

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Model Card](https://img.shields.io/badge/HuggingFace-Model%20Card-FFD21E.svg)](MODEL_CARD.md)

**SpatialCL-KD** is a compact (**3.9M–9.7M parameters**, **<2.1 GB VRAM**), privacy-preserving **continual-learning foundation model for single-cell spatial proteomics** across heterogeneous multiplexed imaging platforms (**CycIF, CODEX, IMC**).

Unlike static pixel-level or fixed-vocabulary spatial proteomics models—which require centralizing all hospital cohorts offline and suffer panel-forgetting collapse when antibody panels change—**SpatialCL-KD** learns sequentially across arriving cohorts with **zero raw-data replay** by combining three clean, non-redundant mechanisms:

1. **Panel-Agnostic Single-Cell Spatial Niche Transformer:** Operates directly on segmented `.h5ad` cell expression + 2D `(X, Y)` spatial $k$-NN neighborhoods with low-rank factorized (`W = B A`) attention/SwiGLU blocks and frozen **ESM-2** (`640-d`) protein language model marker tokens.
2. **Truncated-SVD Low-Rank & Orthogonal Subspace Distillation (`M_{t-1} → M_t`):** Transfers only the top-$r$ high-variance biological eigenmodes while discarding high-rank platform batch noise, paired with an orthonormal historical subspace bank (`U_hist`) to prevent catastrophic forgetting.
3. **Zero-Replay Cross-Panel Virtual-Marker Distillation (VMD):** Stores **zero prior patient cells** (only previously encountered ESM-2 protein vectors, ~300 KB) and queries `M_{t-1}` and `M_t` on current cells using unmeasured historical markers—eliminating cross-panel whole-channel decoding collapse across `CycIF → CODEX → IMC`.

---

## Highlights & Verified Results (7 Pan-Cancer Cohorts, 3 Platforms, 136 ESM-2 Proteins)

### 1. Continual Learning & Ablation Study (3 Seeds: 42, 43, 44)

| Method | Params (M) | ZS Skin CT F1 | ZS Skin Imp *r* | Seen CT F1 | Breast Sub2 (22-cls) F1 | Brain Tx F1 | BWT Imp *r* *(Anti-Forget)* | Batch Int | Composite |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `joint_oracle` *(offline upper bound)* | 4.39 | 0.318 ± 0.015 | 0.514 ± 0.014 | 0.496 ± 0.020 | 0.199 ± 0.018 | 0.142 ± 0.040 | N/A | 0.467 ± 0.016 | 0.5206 ± 0.0064 |
| `naive_ft` | 4.39 | 0.266 ± 0.017 | 0.249 ± 0.062 | 0.486 ± 0.018 | 0.182 ± 0.024 | 0.113 ± 0.035 | -0.415 ± 0.017 | 0.556 ± 0.011 | 0.3323 ± 0.0118 |
| `ewc` | 4.39 | 0.296 ± 0.012 | 0.215 ± 0.044 | 0.485 ± 0.028 | 0.191 ± 0.008 | 0.117 ± 0.016 | -0.416 ± 0.020 | 0.555 ± 0.009 | 0.3333 ± 0.0146 |
| `full_rank_kd` (LwF) | 4.39 | 0.360 ± 0.019 | 0.214 ± 0.005 | 0.528 ± 0.005 | 0.176 ± 0.002 | 0.086 ± 0.005 | -0.364 ± 0.007 | 0.541 ± 0.007 | 0.3733 ± 0.0039 |
| `low_rank_kd_r32` | **3.90** | **0.411 ± 0.019** | 0.246 ± 0.034 | 0.561 ± 0.006 | 0.215 ± 0.008 | 0.125 ± 0.022 | -0.336 ± 0.021 | 0.586 ± 0.019 | 0.4029 ± 0.0048 |
| **`SpatialCL-KD-Small` (Ours)** | **3.90** | 0.398 ± 0.025 | **0.440 ± 0.027** | **0.577 ± 0.007** | **0.234 ± 0.010** | **0.141 ± 0.015** | **-0.208 ± 0.003** | **0.590 ± 0.010** | **0.4812 ± 0.0018** |
| **`SpatialCL-KD-Base` (Ours, 9.7M, 3-seed)** | 9.73 | **0.457 ± 0.021** | **0.450 ± 0.051** | **0.586 ± 0.006** | **0.258 ± 0.004** | 0.136 ± 0.031 | -0.283 ± 0.009 *(BWT_CT: -0.008)* | **0.586 ± 0.004** | **0.4915 ± 0.0145** |

- Paired $t$-test of **`SpatialCL-KD-Small`** vs. baselines on Composite Score: `full_rank_kd` (**$p = 4.04 \times 10^{-4}$**), `low_rank_kd` (**$p = 1.91 \times 10^{-3}$**), `ewc` (**$p = 2.52 \times 10^{-3}$**), `naive_ft` (**$p = 2.57 \times 10^{-3}$**).
- **43% less forgetting** than full-rank LwF and **50% less forgetting** than naïve fine-tuning, while beating the offline `joint_oracle` on **Zero-Shot Unseen Cancer Cell Typing (+8.0%–13.2%)**, **Seen Cell Typing (+8.1%–9.6%)**, **Breast 22-class Subtyping (+3.5%–6.2%)**, and **Batch Integration (+12.3%)**.

### 2. Head-to-Head vs. Official Published External SOTA Packages & Pretrained Checkpoints

All external baselines below were run using their **official published libraries and pretrained checkpoints** (`harmonypy 2.1.0`, `scanpy.pp.combat`, `scvi-tools 1.5.3` `SCVI` + `scArches` query surgery, `cellcharter 0.3.10` + `squidpy 1.8.4`, and `novae 1.1.3` with Hugging Face checkpoint `MICS-Lab/novae-human-0`, matching 99.6% of mapped HGNC marker symbols) on the exact same 7-cohort pan-cancer splits:

| Official Method | Package / Paradigm | ZS Skin CT F1 | ZS Skin Imp *r* | Seen CT F1 | Breast Sub2 F1 | Brain Tx F1 | Batch Int |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Harmony (*Nat. Methods* 2019) | `harmonypy` *(offline transductive)* | 0.389 | N/A | 0.619 | 0.280 | 0.126 | 0.381 |
| ComBat (*Biostatistics* 2007) | `scanpy.pp.combat` *(offline transductive)* | **0.471** | N/A | **0.661** | **0.320** | 0.077 | **0.685** |
| scVI + scArches (*Nat. Methods* '18 / *Nat. Biotech.* '22) | `scvi-tools` *(offline ref + query surgery)* | 0.248 | N/A | 0.581 | 0.271 | 0.115 | 0.628 |
| CellCharter (*Nat. Genet.* 2024) | `cellcharter` *(3-hop spatial aggr. on scVI)* | 0.301 | N/A | 0.489 | 0.206 | 0.105 | 0.518 |
| Novae Zero-Shot (*Nat. Methods* 2025) | `MICS-Lab/novae-human-0` *(RNA spatial FM)* | 0.101 | N/A | 0.255 | 0.079 | **0.184** | 0.668 |
| **`SpatialCL-KD-Small` (Ours, 3.9M, 3-seed)** | **Continual (Zero-Replay, ESM-2)** | 0.398 ± 0.025 | 0.440 ± 0.027 | 0.577 ± 0.007 | 0.234 ± 0.010 | 0.141 ± 0.015 | 0.590 ± 0.010 |
| **`SpatialCL-KD-Base` (Ours, 9.7M)** | **Continual (Zero-Replay, ESM-2)** | **0.450** | **0.492** | **0.592** | **0.261** | 0.131 | **0.591** |

- **`SpatialCL-KD-Base` beats Official CellCharter on all 5 metrics (5–0)**, beats **Official scVI + scArches** by **+20.2 points** on Zero-Shot Skin Cell Typing (`0.450` vs. `0.248`) and on Seen Cell Typing (`0.592` vs. `0.581`), beats **Official Harmony** by **+6.1 points** on Zero-Shot Skin F1 and **+21.0 points** on Batch Integration, and outperforms pretrained transcriptomic **Official Novae** by **4.5×** on Zero-Shot Skin Cell Typing (`0.450` vs. `0.101`) and **2.3×** on Seen Cell Typing (`0.592` vs. `0.255`).

### 3. Raw Multiplex Tissue Image Benchmark vs. Official Pretrained VirTues-SP32 (*Nature* 2026)

Evaluated directly on raw multi-channel pixel stacks across **3 real human cancer image cohorts** (**5 cancer types**, **2 platforms**: Bodenmiller 4-cancer IMC `Zenodo 7624451`, untouched Cords et al. Breast Cancer IMC with 2,185 segmented cells, and MCMICRO `exemplar-001` optical CycIF Lung):

| Model | Params (M) | Compression | Latency (ms) | Speedup | Held-Out CRC *r* | ZS Breast *r* | ZS Breast Cell F1 (Acc) | ZS CycIF *r* |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official `VirTues-SP32` (*Nature* '26) | 42.45 | 1.0× | 30.24 | 1.0× | 0.291 | **0.642** | **0.611** (78.6%) | **0.221** |
| `Scratch MAE Student` | **4.37** | **9.7×** | 1.60 | 18.9× | **0.357** | 0.492 | 0.567 (76.2%) | 0.136 |
| `Full-Rank KD Student` | 5.55 | 7.7× | **1.38** | **21.9×** | 0.356 | 0.504 | 0.556 (74.7%) | 0.148 |
| **`SpatialCL-KD-Img` (Ours)** | **4.37** | **9.7×** | 1.61 | 18.8× | 0.351 | 0.476 | 0.536 (73.7%) | 0.146 |

- Under **3-stage zero-replay continual cross-platform image learning** (`IMC SCCHN+BCC → IMC NSCLC+CRC → CycIF Lung`), `SpatialCL-KD-Img` cuts Stage 1 IMC forgetting by **58% vs. Naïve FT** (`BWT_r = -0.009` vs. `-0.023`) and **52% vs. Full-Rank LwF** (`-0.020`) while achieving the best Zero-Shot Breast IMC virtual staining (`r = 0.495`).

![Raw multiplex virtual staining vs VirTues-SP32](paper/figures/fig7_multiplex_image_inpainting.png)

### 4. External 650-Patient Multi-Institution IMC Validation & 5-Stage Continual Pixel Adaptation

Evaluated strictly zero-shot (frozen `SpatialCL-KD-Img`, 4.37M vs. official `VirTues-SP32`, 42.45M) across **650 real human cancer patients** from three public CC-BY Zenodo IMC cohorts — including two **post-VirTues 2025** cohorts (`IMMUcan 2025`, `Desharnais 2025`) and the 416-patient `Sorin 2023` lung adenocarcinoma atlas:

| External Cohort (Panel) | Method | Params | Virtual Stain *r* / SSIM | Cell Pheno F1 (Bal. Acc) | Primary Clinical Endpoint |
| :--- | :--- | ---: | :---: | :---: | :---: |
| **IMMUcan 2025** *(30 pts, 5 cancers, 38 ch)* | Official `VirTues-SP32` | 42.45M | 0.337 / 0.020 | 0.294 (31.5%) | 14-cls Cell OVR AUROC: 0.797 |
| **IMMUcan 2025** *(30 pts, 5 cancers, 38 ch)* | **`SpatialCL-KD-Img` (Ours)** | **4.37M** | **0.415 / 0.173** *(+23% r, 8.6× SSIM)* | **0.297 (31.9%)** | **14-cls Cell OVR AUROC: 0.808** |
| **Desharnais 2025** *(204 pts, LUAD/LUSC, 15 ch)* | Official `VirTues-SP32` | 42.45M | **0.149** / 0.067 | **0.293** (33.1%) | LUAD vs. LUSC AUROC: **0.946** (F1 0.853) |
| **Desharnais 2025** *(204 pts, LUAD/LUSC, 15 ch)* | **`SpatialCL-KD-Img` (Ours)** | **4.37M** | 0.122 / **0.080** | 0.283 (**33.5%**) | LUAD vs. LUSC AUROC: **0.888** (+23.0 vs. raw) |
| **Sorin 2023** *(416 pts, LUAD, 15 ch)* | Official `VirTues-SP32` | 42.45M | **0.121 / 0.051** | **0.420** (44.2%) | 5-cls Histology AUROC: 0.656 (F1 0.324) |
| **Sorin 2023** *(416 pts, LUAD, 15 ch)* | **`SpatialCL-KD-Img` (Ours)** | **4.37M** | 0.082 / 0.048 | 0.417 (**46.2%**) | **5-cls Histology AUROC: 0.674 (F1 0.354)** |

- **5-Stage Multi-Institution Zero-Replay Continual Pixel Adaptation** (`Bodenmiller 38ch → IMMUcan '25 38ch → Desharnais '25 15ch uint8 → Sorin '23 15ch uint8 → CycIF 8ch`): `SpatialCL-KD-Img (Zero-Replay VMD)` cuts mean IMC forgetting by **49% vs. Naïve FT** (`Mean BWT = -0.0336` vs. `-0.0657`) and **30% vs. Full-Rank LwF** (`-0.0480`), achieving the highest final retention on **all 4 IMC cohorts** (`Mean Final IMC r = 0.2344` vs. `0.2264` LwF / `0.2145` Naïve).

![External 650-patient Zenodo IMC validation and 5-stage continual pixel adaptation](paper/figures/fig8_external_zenodo_benchmark.png)

### 5. Arrival-Order Invariance & Spectral Rank Sensitivity (3-Seed Reviewer Ablations)

- **Arrival-Order Invariance (Single-Cell):** Reversing arrival order (`IMC → CODEX → CycIF`, 3 seeds) still cuts forgetting by **55% vs. Naïve FT** (`-0.097 ± 0.003` vs. `-0.216 ± 0.004`) and **51% vs. Full-Rank LwF** (`-0.199 ± 0.005`); interleaved order (`CODEX → IMC → CycIF`) cuts forgetting by **58% vs. Naïve FT** and **44% vs. LwF**.
- **SVD Rank-$r$ Sweep ($r \in \{8, 16, 32, 64, 128\}$, 3 seeds):** Smooth inverted-U peak at $r \in \{32, 64\}$ (`0.4812–0.4832`), remaining tightly within `0.476–0.483` across a $16\times$ span of $r$ ($>+0.10$ above LwF `0.3733`).
- **5-Stage Pixel Continual (3 seeds & Reversed Optical-to-IMC):** Statistically significant anti-forgetting across 3 seeds (`Mean BWT = -0.0399 ± 0.0056`, **p = 0.0113 vs. Naïve FT**, **p = 0.0115 vs. LwF**), and **60% less forgetting** under reversed `CycIF 8ch → IMC 38ch` panel expansion (`-0.0215` vs. `-0.0539`).

![Robustness ablations across arrival orders, SVD ranks, and 3-seed pixel continual streams](paper/figures/fig9_reviewer_ablations.png)

### Visual Overview
| Multi-Seed Continual Ablation | Per-Marker Leave-One-Protein-Out Imputation |
| :---: | :---: |
| ![Multi-seed ablation](paper/figures/fig1_multiseed_ablation.png) | ![Per-marker imputation](paper/figures/fig4_per_marker_imputation.png) |
| **Cross-Platform Biological Integration** | **Zero-Shot Clinical Spatial Attention (CTCL Invasive Front)** |
| ![Cross-platform embedding](paper/figures/fig5_cross_platform_umap.png) | ![Spatial attention map](paper/figures/fig6_spatial_attention_map.png) |

---

## Installation:

```bash
git clone https://github.com/rizwanqureshi123/spatial-cl-kd.git
cd spatial-cl-kd
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[esm2,baselines]"
```

---

## 5-Line Inference Quickstart

```python
from spatial_kd import SpatialCLKDPipeline

pipe = SpatialCLKDPipeline.from_pretrained(
    "checkpoints/spatial_cl_kd_base.pt",
    esm2_cache="cache/esm2_real_640d.npz",
)

# 1. Extract single-cell & spatial niche representations from any .h5ad
out = pipe.encode_h5ad("my_tumor_fov.h5ad")
print(out["center_embed"].shape, out["niche_embed"].shape)  # [N_cells, 384]

# 2. Zero-shot impute arbitrary protein targets (measured or unmeasured) via ESM-2
imputed = pipe.impute_markers("my_tumor_fov.h5ad", query_markers=["CD3", "FOXP3", "PD1", "PDL1", "CD30"])
```

Or run via CLI:
```bash
python examples/quickstart_inference.py \
  --checkpoint checkpoints/spatial_cl_kd_base.pt \
  --esm2-cache cache/esm2_real_640d.npz \
  --h5ad path/to/sample.h5ad
```

---

## Reproducing All Paper Experiments (Single GPU)

```bash
# Step 1: Pre-shard .h5ad cohorts (strict FOV/donor 80/20 split + 2D cKDTree k-NN + 259->136 marker harmonization)
python scripts/prepare_pop_os_shards.py \
  --data-root /path/to/Spatial_Omics \
  --out-dir cache/shards

# Step 2: Fetch canonical human UniProt sequences & cache real ESM-2 (150M, 640-d) marker embeddings once
python scripts/build_real_esm2_cache.py \
  --shards-index cache/shards/shards_index.json \
  --out-npz cache/esm2_real_640d.npz

# Step 3: Run 3-seed continual benchmark + scaled SpatialCL-KD-Base + LaTeX tables & 300-DPI figures
python scripts/run_multiseed_paper.py \
  --shard-dir cache/shards \
  --esm2-path cache/esm2_real_640d.npz \
  --seeds 42 43 44 \
  --run-scaled-base

# Step 4: Run patient-grouped clinical MIL, LOPO per-marker imputation, UMAP & spatial attention figures
python scripts/run_clinical_and_bio_discovery.py \
  --checkpoint runs/paper_3seed/scaled_base/spatial_cl_kd_r48/final_checkpoint.pt \
  --data-root /path/to/Spatial_Omics \
  --shard-dir cache/shards \
  --esm2-path cache/esm2_real_640d.npz

# Step 5: Run official published external SOTA packages & checkpoints (harmonypy, ComBat, scvi-tools/scArches, cellcharter, novae)
python scripts/run_real_official_baselines.py --shard-dir cache/shards

# Step 6: Run raw multiplex pixel-image benchmark vs. official pretrained VirTues-SP32 (IMC + CycIF, Table 5, Fig 7)
python scripts/run_multiplex_image_benchmark.py \
  --bodenmiller-dir /path/to/bodenmiller_imc \
  --cycif-dir /path/to/exemplar-001 \
  --virtues-root /path/to/virtues \
  --virtues-ckpt /path/to/virtues-sp32/model.safetensors \
  --esm2-path cache/esm2_real_640d.npz

# Step 7 (Optional): Download & inspect public CC-BY Zenodo IMC cohorts (Desharnais 2025, IMMUcan 2025, Sorin 2023, Jacob 2026; ~3.8 GB starter pack)
python scripts/download_zenodo_imc.py --list
python scripts/download_zenodo_imc.py \
  --out-dir data/zenodo_imc \
  --esm2-path cache/esm2_real_640d.npz

# Run zero-shot external raw-pixel virtual staining & patient-grouped clinical probe on any downloaded Zenodo IMC cohort
python scripts/eval_external_zenodo_imc.py \
  --cohort-dir data/zenodo_imc/desharnais_2025 \
  --esm2-path cache/esm2_real_640d.npz \
  --student-ckpt runs/multiplex_images/spatial_cl_kd_img_distilled.pt \
  --out-json runs/multiplex_images/external_desharnais_2025.json
```

---

## Repository Structure

```text
spatial-kd-fm/
├── src/spatial_kd/
│   ├── api.py                   # Public SpatialCLKDPipeline inference API
│   ├── data/marker_vocab.py     # 259 -> 136 canonical marker harmonization + ESM-2 loader
│   ├── distillation/losses.py   # Low-Rank SVD Subspace KD, Cross-Modal ESM-2, Multi-Teacher RADIO, Self-Distill
│   ├── imaging/
│   │   ├── model.py             # SpatialCL-KD-Img compact low-rank multiplex pixel-image model (4.37M)
│   │   └── zenodo_imc.py        # Public Zenodo IMC catalog (9 cohorts), resumable downloader, ESM-2 inspector & manifest builder
│   ├── models/low_rank.py       # LowRankLinear (W = B A) + truncated-SVD weight initializer
│   └── single_cell/
│       ├── data.py              # Pre-sharded single-cell spatial k-NN niche loader
│       ├── model.py             # SpatialCLKDModel (2D relative spatial niche Transformer + ESM-2 decoder)
│       └── continual.py         # 4-Stage Continual Low-Rank KD + Zero-Replay VMD + 6-task evaluator
├── scripts/                     # End-to-end prep, ESM-2 caching, 3-seed benchmarks, clinical MIL, SOTA, VirTues-SP32 & Zenodo IMC scripts
├── docs/                        # Static GitHub Pages academic project site
├── examples/                    # Minimal inference quickstart script
├── paper/                       # LaTeX manuscript (main.tex, references.bib, 7 tables, 10 300-DPI figures)
├── MD_ANDERSON_PROTOCOL.md      # 1-page collaborator validation & checkpoint download protocol
├── tests/                       # Unit & end-to-end smoke tests
├── MODEL_CARD.md                # Hugging Face model card
├── CITATION.cff                 # GitHub citation metadata
└── LICENSE                      # MIT License
```

---

## Citation

```bibtex
@misc{qureshi2026spatialclkd,
  title  = {SpatialCL-KD: Continual Low-Rank Knowledge Distillation for Pan-Cancer Spatial Proteomics Foundation Models},
  author = {Qureshi, Rizwan},
  year   = {2026},
  note   = {Preprint and open-source release}
}
```

## Acknowledgments
Inspired by advances in spatial proteomics foundation modeling and knowledge distillation including **VirTues** (*Nature* 2026), **KRONOS** (`arXiv:2506.03373`), **ESM-2** (*Science* 2023), **AM-RADIO** (CVPR 2024), and **Multiplexformer**.
