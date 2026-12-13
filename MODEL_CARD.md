---
license: mit
tags:
  - biology
  - spatial-proteomics
  - foundation-model
  - continual-learning
  - knowledge-distillation
  - oncology
library_name: pytorch
---

# Model Card: SpatialCL-KD (`SpatialCL-KD-Small` & `SpatialCL-KD-Base`)

**SpatialCL-KD** is a compact, continual-learning single-cell spatial proteomics foundation model trained via **Low-Rank SVD Subspace Distillation**, **Orthogonal Historical Subspace Preservation**, and **Zero-Replay Cross-Panel Virtual-Marker Distillation (VMD)** grounded in frozen **ESM-2** (`facebook/esm2_t30_150M_UR50D`, 640-d) protein embeddings.

## Model Variants

| Variant | Parameters | Backbone (`d_model`, `depth`, `heads`) | KD Rank `r` | Peak VRAM (`bf16`) | ZS Skin CT F1 | ZS Skin Imp *r* | Seen CT F1 | Breast Sub2 F1 | Batch Integration |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SpatialCL-KD-Small` | `3.90M` | `(256, 5, 8)` low-rank (`0.5`) | `32` | `1.6 GB` | `0.398 ± 0.025` | `0.440 ± 0.027` | `0.577 ± 0.007` | `0.234 ± 0.010` | `0.590 ± 0.010` |
| **`SpatialCL-KD-Base`** | **`9.73M`** | **`(384, 6, 8)` low-rank (`0.5`)** | **`48`** | **`2.1 GB`** | **`0.450`** | **`0.492`** | **`0.592`** | **`0.261`** | **`0.591`** |

## Training Data (4-Stage Sequential Arrival, Zero Raw-Data Replay)
Trained sequentially across 6 harmonized human pan-cancer & reference cohorts (3 platforms: **CycIF, CODEX, IMC**; 136 canonical human UniProt proteins) with `CODEX_human_Skin_ctcl_schuerch-16` permanently held out for zero-shot evaluation:
1. **Stage 1 (CycIF):** Colorectal Cancer (`LinCell-10`, 23 markers)
2. **Stage 2 (CycIF):** Brain Glioma (`Coy-11`, 33 markers)
3. **Stage 3 (CODEX):** Healthy Intestine (`Hickey-35`, 45 markers) + Brain Glioma Immunotherapy (55 markers)
4. **Stage 4 (IMC):** Bladder Cancer (`IMMUcan / ElingSchulz-28`, 38 markers) + Breast Cancer (`Cords-33`, 37 markers)

## Intended Use
- Single-cell (`center_embed`) and spatial microenvironment (`niche_embed`) representation extraction from segmented spatial proteomics `.h5ad` files (`X` pre-normalized via winsorized `arcsinh` quantile scaling; coordinates in `obs["X"], obs["Y"]` or `obsm["spatial"]`).
- Zero-shot whole-channel protein imputation for measured or unmeasured protein targets via ESM-2 embeddings.
- Privacy-preserving continual adaptation to new hospital cohorts and antibody panels without replaying prior patient data.

## Limitations & Ethical Considerations
- Research use only; not validated for clinical diagnostic decision-making.
- Pretrained on segmented single-cell proteomics (`.h5ad`); does not directly ingest raw multi-channel pixel OME-TIFFs without prior cell segmentation.
- Patient-level clinical AUROC on ultra-small cohorts (7–14 patients) remains constrained by donor sample size; scaling to larger clinical survival cohorts (e.g., METABRIC, Danenberg, Jackson) is ongoing.
