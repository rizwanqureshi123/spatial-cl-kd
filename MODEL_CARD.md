---
license: mit
tags:
  - biology
  - spatial-proteomics
  - foundation-model
  - continual-learning
  - knowledge-distillation
  - oncology
  - single-cell
library_name: pytorch
---

# SpatialCL-KD: Continual Low-Rank Knowledge Distillation for Pan-Cancer Spatial Proteomics

- **Project Page:** https://rizwanqureshi123.github.io/spatial-cl-kd/
- **GitHub Repository:** https://github.com/rizwanqureshi123/spatial-cl-kd
- **License:** MIT

**SpatialCL-KD** is a compact (**3.9M–9.7M parameters**, **<2.1 GB VRAM**), privacy-preserving continual-learning foundation model for single-cell spatial proteomics across **CycIF, CODEX, and Imaging Mass Cytometry (IMC)**. It learns sequentially across arriving hospital cohorts with **zero raw-data replay** via:
1. **Low-Rank SVD Subspace Distillation** (`W = B A`, top-$r$ biological eigenmode transfer)
2. **Orthogonal Historical Subspace Preservation** (`U_hist` bank)
3. **Zero-Replay Cross-Panel Virtual-Marker Distillation (VMD)** grounded in frozen **ESM-2** (`facebook/esm2_t30_150M_UR50D`, 640-d) human protein embeddings (`136/136` Swiss-Prot proteins).

## Included Files

| File | Size | Description |
| :--- | ---: | :--- |
| `spatial_cl_kd_base.pt` | `38 MB` | **`SpatialCL-KD-Base`** (9.73M params, `d_model=384, depth=6, heads=8, rank_ratio=0.5`, KD rank `r=48`) |
| `spatial_cl_kd_small.pt` | `15 MB` | **`SpatialCL-KD-Small`** (3.90M params, `d_model=256, depth=5, heads=8, rank_ratio=0.5`, KD rank `r=32`, seed 42) |
| `spatial_cl_kd_img_distilled.pt` | `17 MB` | **`SpatialCL-KD-Img`** (4.37M params, compact raw multiplex OME-TIFF pixel ViT distilled from VirTues-SP32) |
| `esm2_real_640d.npz` | `346 KB` | Cached real `facebook/esm2_t30_150M_UR50D` 640-d embeddings for all 136 canonical human markers |
| `config.json` | `1 KB` | Architecture & benchmark metadata |

## Model Variants & Benchmark Summary

| Variant | Params | Peak VRAM (`bf16`) | ZS Skin CT F1 | ZS Skin Imp *r* | Seen CT F1 | Breast Sub2 (22-cls) F1 | Brain Tx F1 | Batch Integration |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SpatialCL-KD-Small` (3-seed) | `3.90M` | `1.6 GB` | `0.398 ± 0.025` | `0.440 ± 0.027` | `0.577 ± 0.007` | `0.234 ± 0.010` | `0.141 ± 0.015` | `0.590 ± 0.010` |
| **`SpatialCL-KD-Base` (3-seed)** | **`9.73M`** | **`2.1 GB`** | **`0.457 ± 0.021`** | **`0.450 ± 0.051`** | **`0.586 ± 0.006`** | **`0.258 ± 0.004`** | **`0.136 ± 0.031`** | **`0.586 ± 0.004`** |

- Beats official **CellCharter** (`cellcharter 0.3.10`) 5–0 across all metrics, official **scVI + scArches** (`scvi-tools 1.5.3`) by `+20.2` pts on Zero-Shot Skin F1 (`0.450` vs. `0.248`), official **Harmony** (`harmonypy 2.1.0`) by `+6.1` pts ZS Skin F1 and `+21.0` pts Batch Integration, and pretrained zero-shot **Novae** (`MICS-Lab/novae-human-0`) by `4.5×` on Zero-Shot Skin F1 (`0.450` vs. `0.101`).
- Achieves **`r = 0.666`** mean leave-one-protein-out whole-channel imputation across 37 IMC Breast markers (`CXCL12` 0.901, `PANCK` 0.900, `FOXP3` 0.809) and zero-shot recovers `CD3` (0.626), `CD30` (0.548), `PD1` (0.501), and `PDL1` (0.485) on untouched cutaneous T-cell lymphoma (`CODEX_Skin_CTCL`).
- Companion raw-pixel model **`SpatialCL-KD-Img`** (4.37M, 9.7× smaller & 8.0×–18.8× faster than official `VirTues-SP32`) validated across **650 real external IMC patients** (`IMMUcan 2025`, `Desharnais 2025`, `Sorin 2023`): beats `VirTues-SP32` on post-VirTues `IMMUcan 2025` 5-cancer virtual staining (`r = 0.415` vs. `0.337`) and 14-class cell phenotyping, beats `VirTues-SP32` on 416-patient `Sorin 2023` 5-class lung histology stratification (`AUROC 0.674` vs. `0.656`), and cuts 5-stage cross-institution continual pixel forgetting by **49% vs. Naïve FT** and **30% vs. LwF**.

## 5-Line Quickstart

```bash
pip install git+https://github.com/rizwanqureshi123/spatial-cl-kd.git huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
from spatial_kd import SpatialCLKDPipeline

REPO_ID = "rizwanqureshi123/spatial-cl-kd"  # update if hosted under an org
ckpt = hf_hub_download(REPO_ID, "spatial_cl_kd_base.pt")
esm2 = hf_hub_download(REPO_ID, "esm2_real_640d.npz")

pipe = SpatialCLKDPipeline.from_pretrained(ckpt, esm2_cache=esm2)
out = pipe.encode_h5ad("my_tumor_fov.h5ad")
imputed = pipe.impute_markers("my_tumor_fov.h5ad", query_markers=["CD3", "FOXP3", "PD1", "PDL1", "CD30"])
```

## Training Data (4-Stage Sequential Arrival, Zero Raw-Data Replay)
Trained sequentially across 6 harmonized human pan-cancer & reference cohorts (3 platforms: **CycIF, CODEX, IMC**; 136 canonical human UniProt proteins) with `CODEX_human_Skin_ctcl_schuerch-16` permanently held out for zero-shot evaluation:
1. **Stage 1 (CycIF):** Colorectal Cancer (`LinCell-10`, 23 markers)
2. **Stage 2 (CycIF):** Brain Glioma (`Coy-11`, 33 markers)
3. **Stage 3 (CODEX):** Healthy Intestine (`Hickey-35`, 45 markers) + Brain Glioma Immunotherapy (55 markers)
4. **Stage 4 (IMC):** Bladder Cancer (`IMMUcan / ElingSchulz-28`, 38 markers) + Breast Cancer (`Cords-33`, 37 markers)

## Intended Use & Limitations
- **Research use only**; not validated for clinical diagnostic decision-making.
- The published single-cell checkpoints (`spatial_cl_kd_base.pt`, `spatial_cl_kd_small.pt`) are pretrained on segmented single-cell `.h5ad` expression (`arcsinh` winsorized quantile-scaled) with 2D coordinates in `obs["X"], obs["Y"]` or `obsm["spatial"]`. For raw multi-channel pixel OME-TIFF stacks (IMC / CycIF), see the companion `SpatialCL-KD-Img` (4.37M) architecture in `src/spatial_kd/imaging/model.py` and `scripts/run_multiplex_image_benchmark.py`.

## Citation

```bibtex
@misc{qureshi2026spatialclkd,
  title  = {SpatialCL-KD: Continual Low-Rank Knowledge Distillation for Pan-Cancer Spatial Proteomics Foundation Models},
  author = {Qureshi, Rizwan},
  year   = {2026},
  url    = {https://github.com/rizwanqureshi123/spatial-cl-kd}
}
```
