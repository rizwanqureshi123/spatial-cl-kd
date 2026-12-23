# MD Anderson External Validation & Collaborator Protocol (`SpatialCL-KD v0.5.0`)

This 1-page guide enables privacy-preserving local evaluation of **SpatialCL-KD** behind an institutional firewall (zero raw slides, cell tables, or PHI leave the institution; only aggregate `metrics.json` and anonymized plots are shared).

---

## 1. Quick Setup & Pretrained Checkpoints (`~70 MB` Total)

```bash
git clone https://github.com/rizwanqureshi123/spatial-cl-kd.git
cd spatial-cl-kd
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[imaging,baselines]"
```

Download all 4 verified checkpoints directly from **GitHub Release `v0.5.0`** (`< 70 MB` total):

```bash
mkdir -p checkpoints cache
BASE_URL="https://github.com/rizwanqureshi123/spatial-cl-kd/releases/download/v0.5.0"
curl -L -o checkpoints/spatial_cl_kd_base.pt          "$BASE_URL/spatial_cl_kd_base.pt"
curl -L -o checkpoints/spatial_cl_kd_small.pt         "$BASE_URL/spatial_cl_kd_small.pt"
curl -L -o checkpoints/spatial_cl_kd_img_distilled.pt "$BASE_URL/spatial_cl_kd_img_distilled.pt"
curl -L -o cache/esm2_real_640d.npz                   "$BASE_URL/esm2_real_640d.npz"
```

---

## 2. Priority Cohort Protocol (`V2`, `V1`, `D5`, `D3`)

| Priority | Cohort | Modality & Scale | Primary Endpoints (Strict Patient-Grouped 5-Fold CV) |
| :--- | :--- | :--- | :--- |
| **1** | **`V2` — *Cancer Cell* 2024 NSCLC** | IMC (1,070 patients, 2,070 cores) | Overall survival (C-index, KM log-rank *p*), prognostic group AUROC, LUAD/LUSC subtype |
| **2** | **`V1` — *Nat. Genet.* 2025 DLBCL** | CODEX (78 tumors + 5 normal, 6 TMAs) | Anatomic site (IPS vs. nodal vs. extranodal) & EBV (EBER) AUROC, zero-shot cell F1 |
| **3** | **`D5` — *Nat. Med.* 2024 Met. Breast** | CODEX + Protein (60 pts, 67 biopsies, 9 sites) | Receptor subtype (ER/PR/HER2), metastatic site & histology AUROC, continual site shift |
| **4** | **`D3` — `SPATCH` (*Nat. Commun.* 2025)** | CODEX + paired ST/H&E (HCC Liver, COAD, OV) | Unseen Liver/Ovarian zero-shot imputation (*r*), cross-modal CODEX $\to$ ST alignment |

---

## 3. Running Local Evaluation (Zero Data Leaves the Institution)

### A. Single-Cell `.h5ad` Cohorts (CODEX or Segmented IMC)
```python
from spatial_kd import SpatialCLKDPipeline

pipe = SpatialCLKDPipeline.from_pretrained(
    "checkpoints/spatial_cl_kd_base.pt",
    esm2_cache="cache/esm2_real_640d.npz",
)
# Extracts [N_cells, 384] center & niche embeddings (auto-canonicalizes panel -> ESM-2)
out = pipe.encode_h5ad("cohort_fov.h5ad")
# Leave-one-protein-out / zero-shot marker imputation
imp = pipe.impute_markers("cohort_fov.h5ad", query_markers=["CD3", "CD8A", "FOXP3", "PD1", "PDL1", "PANCK"])
```

### B. Raw Multiplex Pixel Stacks (`.tiff` / `.ome.tiff`)
```bash
python scripts/eval_external_zenodo_imc.py \
  --cohort-dir /path/to/cohort_dir \
  --esm2-path cache/esm2_real_640d.npz \
  --student-ckpt checkpoints/spatial_cl_kd_img_distilled.pt \
  --clinical-csv /path/to/clinical_metadata.csv \
  --roi-col roi_id \
  --label-col outcome_or_subtype \
  --patient-col patient_id \
  --out-json results/cohort_metrics.json
```

> **Custom Antibody Panels:** If a cohort contains protein markers outside the 136 canonical human proteins in `cache/esm2_real_640d.npz`, send only the plain text list of marker names (or run `scripts/build_real_esm2_cache.py` locally with `facebook/esm2_t30_150M_UR50D`).

---

## 4. What to Share Back
- Only aggregate JSON reports (`results/*.json`: AUROC, C-index, Macro-F1, Pearson *r*, SSIM, BWT, latency/VRAM) and anonymized summary plots (Kaplan–Meier / ROC / bar charts). No patient identifiers, raw TIFFs, or `.h5ad` matrices are needed.
