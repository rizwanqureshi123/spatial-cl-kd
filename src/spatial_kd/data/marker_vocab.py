"""Canonical spatial proteomics marker vocabulary & ESM-2 embedding lookup.

Includes comprehensive harmonization for all 259 raw marker names observed in
`Spatial_Omics/normalization_stats.json` (CODEX, CycIF, IMC cohorts).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import TYPE_CHECKING, Iterable

import numpy as np

if TYPE_CHECKING:
    import torch

# Technical / autofluorescence / unnamed blank channels to exclude from modeling
ARTIFACT_MARKERS: set[str] = {str(i) for i in range(1, 20)} | {
    "AF1",
    "AF2",
    "BLANK",
    "EMPTY",
    "BACKGROUND",
}

# Exact & normalized synonym mappings covering all 259 markers across CODEX/CycIF/IMC
MARKER_ALIASES: dict[str, str] = {
    # Pan-keratins & cytokeratins
    "PAN-CK": "PANCK",
    "PAN_CK": "PANCK",
    "CKPAN": "PANCK",
    "PANCYTOKERATIN": "PANCK",
    "PANCYTO/KERATINEPITHELIAL": "PANCK",
    "KERATINEPITHELIAL": "PANCK",
    "CYTOKERATIN": "PANCK",
    "KERATIN": "PANCK",
    "AE1/AE3": "PANCK",
    "CK8-18": "KRT8_18",
    "CK8/18": "KRT8_18",
    "CK8_18": "KRT8_18",
    "CK818": "KRT8_18",
    "KRT14": "CK14",
    # Immune checkpoints & exhaustion
    "PD-L1": "PDL1",
    "PD_L1": "PDL1",
    "CD274": "PDL1",
    "PD-1": "PD1",
    "PD_1": "PD1",
    "PDCD1": "PD1",
    "TIM-3": "TIM3",
    "TIM_3": "TIM3",
    "IDO-1": "IDO1",
    "IDO_1": "IDO1",
    "IDO": "IDO1",
    "CD134": "OX40",
    # Antigen presentation & MHC
    "HLA-DR": "HLADR",
    "HLA_DR": "HLADR",
    "HLADPDQDR": "HLADR",
    "HLA-ABC": "HLA_ABC",
    "HLAABC": "HLA_ABC",
    "MHC-I": "HLA_ABC",
    "MHCI": "HLA_ABC",
    "HLACLASS1A,B,ANDC,NA-K-ATPASE": "HLA_ABC",
    "HLACLASS1A,B,ANDC,NA-K-ATPASEALPHA1": "HLA_ABC",
    # T / B / Myeloid lineage & activation
    "CD8": "CD8A",
    "CD3EPSI": "CD3",
    "CD11B_1": "CD11B",
    "CD11B1": "CD11B",
    "FOXP3+": "FOXP3",
    "GRANZYMEB": "GZMB",
    "GRZB": "GZMB",
    "MYELOPEROXIDASEMPO": "MPO",
    "AIF-1": "IBA1",
    "AIF1": "IBA1",
    "T-BET": "TBET",
    "ARGINASE-1": "ARG1",
    "ARGINASE1": "ARG1",
    "MASTCELL-TRYPTASE": "TPSAB1",
    "MASTCELLTRYPTASE": "TPSAB1",
    "PU_1": "PU1",
    # Proliferation, cell cycle, apoptosis & signaling
    "KI-67": "KI67",
    "KI_67": "KI67",
    "KI67PT198": "KI67",
    "MKI67": "KI67",
    "P53": "TP53",
    "C-MYC": "MYC",
    "CMYC": "MYC",
    "C_MYC": "MYC",
    "CLEAVEDPARP": "CPARP",
    "C_PARP_C_CASP3": "CPARP",
    "CLEAVEDPARP/CLEAVEDCASPASE3": "CPARP",
    "C-CASPASE3": "CCASP3",
    "CCASPASE3": "CCASP3",
    "PHOSPHOHISTONE": "PHH3",
    "HH3_PH": "PHH3",
    "HH3PH": "PHH3",
    "PHOSPHOS6": "PS6",
    "PHOSPHOMTOR": "PMTOR",
    "PHOSPHOERK12": "PERK",
    "ERK1_2": "PERK",
    "ERK12": "PERK",
    "HIF-1A": "HIF1A",
    # Tumor receptors & hypoxia
    "CAIX": "CA9",
    "CARBONICANHYDRASE": "CA9",
    "CARBONICANHYDRASEIX": "CA9",
    "HER2(3B5)": "HER2",
    "HER2(D8F12)": "HER2",
    "C-ERBB-2-HER2": "HER2",
    "CERBB2HER2": "HER2",
    "ESTROGE": "ER",
    "PROGESTERONERECEPTORA/B": "PR",
    "MUC-1": "MUC1",
    "IDH-1_R132H": "IDH1",
    "IDH1R132H": "IDH1",
    # Adhesion, EMT, stroma & vasculature
    "E-CADHERIN": "ECAD",
    "ECADHERIN": "ECAD",
    "ECADHE": "ECAD",
    "E_CADHERIN": "ECAD",
    "CDH1": "ECAD",
    "B-CATENIN": "CTNNB1",
    "BETA_CATENIN": "CTNNB1",
    "BETACATENIN": "CTNNB1",
    "BCATEN": "CTNNB1",
    "BCATENIN": "CTNNB1",
    "CADHERIN-11": "CDH11",
    "CADHERIN11": "CDH11",
    "VIMENTIN": "VIM",
    "VIMENTI": "VIM",
    "A-SMA": "SMA",
    "ASMA": "SMA",
    "ALPHA-SMA": "SMA",
    "ACTA2": "SMA",
    "FIBRONE": "FN1",
    "FIBRONECTIN": "FN1",
    "COLLAGEN": "COL1",
    "COLLAGEN1": "COL1",
    "COLLAGENIV": "COL4",
    "CAVEOLIN-1": "CAV1",
    "CAVEOLIN1": "CAV1",
    "PODOPLANIN": "PDPN",
    "LYVE-1": "LYVE1",
    "PDGFR-B": "PDGFRB",
    "CXCL-12": "CXCL12",
    "CD31-VWF": "CD31_VWF",
    "VWF_CD31": "CD31_VWF",
    "VWFCD31": "CD31_VWF",
    "BETA-TUBULIN": "TUBB",
    "BETATUBULIN": "TUBB",
    # Neural / glial
    "P75": "NGFR",
    "P75(CD271)": "NGFR",
    # Nuclear / histones
    "HISTONEH3": "H3",
    "HH3_TOTAL": "H3",
    "HH3TOTAL": "H3",
    "1261726IN113DIHISTONEH3CLONE:D1H2": "H3",
    "473968LA139DIHISTONEH3CLONE:C36B11": "H3",
    "DNA1": "DNA",
    "DNA2": "DNA",
    "IR191": "DNA",
    "IR193": "DNA",
    "DAPI": "DNA",
    "HOECHST": "DNA",
}

# Biological functional modules used for deterministic structured fallback embeddings
# when precomputed ESM-2 embeddings are not provided.
BIOLOGICAL_MODULES: dict[str, list[str]] = {
    "t_cell": [
        "CD3", "CD4", "CD8A", "CD2", "CD5", "CD7", "CD25", "CD27", "CD39", "CD45RA",
        "CD45RO", "CD62L", "CD69", "CD127", "FOXP3", "PD1", "LAG3", "TIM3", "GZMB",
        "ICOS", "OX40", "GITR", "TBET", "TCF7", "TOX1", "GATA3", "CCR4", "CCR6", "VISTA",
    ],
    "b_cell": ["CD20", "CD19", "CD21", "CD38", "CD79A", "CD138", "PAX5", "CXCR5", "CXCL13"],
    "myeloid": [
        "CD68", "CD163", "CD206", "CD11B", "CD11C", "CD14", "CD15", "CD16", "CD33",
        "CD40", "CD45", "CD47", "CD56", "CD57", "CD66", "CD74", "CD80", "CD161", "CD162",
        "CD164", "CD303", "CD1A", "HLADR", "HLA_ABC", "B2M", "IDO1", "PDL1", "MPO",
        "IBA1", "TMEM119", "CX3CR1", "CXCR2", "ARG1", "S100A9", "MMP9", "MMP12", "TPSAB1",
        "PU1", "CD117", "CATHEPSIND",
    ],
    "epithelial_tumor": [
        "PANCK", "KRT8_18", "CK5", "CK7", "CK14", "CK19", "ECAD", "EPCAM", "CTNNB1",
        "HER2", "ER", "PR", "EGFR", "CDX2", "MUC1", "MUC2", "ADEFENSIN5", "ITLN1", "CHGA",
        "SOX9", "CA9", "HIF1A", "CD24", "CD30", "CD44", "CD73", "S100", "SOX10", "MITF",
        "SLUG", "TWIST", "NAKATPASE",
    ],
    "neural_glia": ["GFAP", "OLIG2", "SOX2", "NGFR", "SYNAPTOPHYSIN", "NEUROD1", "MECP2", "IDH1"],
    "proliferation_signaling": [
        "KI67", "PCNA", "PHH3", "TP53", "P21", "MYC", "BCL2", "SURVIVIN", "PARP",
        "CPARP", "CCASP3", "PH2AX", "PERK", "PS6", "PMTOR", "FOXO3A", "CD71", "CD36",
    ],
    "stroma_vascular": [
        "SMA", "VIM", "COL1", "COL4", "FN1", "FAP", "FSP1", "DESMIN", "CDH11", "CD90",
        "CD10", "CD49A", "CD49F", "PDGFRA", "PDGFRB", "CAV1", "CD31", "CD34", "CD146",
        "VWF", "CD31_VWF", "PDPN", "LYVE1", "PNAD", "VCAM1", "CCL21", "CXCL12", "TUBB",
    ],
    "nuclear": ["DNA", "H3", "H3K27ME3", "LAMINABC", "LMNB1"],
}


def is_artifact_marker(name: str) -> bool:
    """Return True for technical / autofluorescence / numeric blank channels."""
    raw = re.sub(r"\s+", "", name.strip().upper())
    return raw in ARTIFACT_MARKERS or raw.isdigit()


def canonicalize_marker(name: str) -> str:
    """Normalize heterogeneous antibody/gene marker strings to canonical symbols."""
    cleaned = re.sub(r"\s+", "", name.strip().upper())
    if cleaned in MARKER_ALIASES:
        return MARKER_ALIASES[cleaned]
    # Strip isotope tags like (141Pr) or _170Er commonly found in IMC/MIBI
    cleaned = re.sub(r"\([0-9]+[A-Z]+\)$", "", cleaned)
    cleaned = re.sub(r"_[0-9]+[A-Z]+$", "", cleaned)
    if cleaned in MARKER_ALIASES:
        return MARKER_ALIASES[cleaned]
    compact = cleaned.replace("-", "").replace("_", "")
    return MARKER_ALIASES.get(compact, compact)


class MarkerVocabulary:
    """Maps canonical marker names to integer IDs and semantic protein vectors (ESM-2)."""

    def __init__(self, plm_dim: int = 640) -> None:
        self.plm_dim = plm_dim
        self.marker_to_id: dict[str, int] = {"<PAD>": 0}
        self.id_to_marker: list[str] = ["<PAD>"]
        self._embeddings: dict[str, np.ndarray] = {
            "<PAD>": np.zeros(plm_dim, dtype=np.float32)
        }
        self._module_centroids: dict[str, np.ndarray] = self._init_module_centroids()

    def _init_module_centroids(self) -> dict[str, np.ndarray]:
        centroids: dict[str, np.ndarray] = {}
        for mod_name in sorted(BIOLOGICAL_MODULES):
            seed = int(hashlib.sha256(f"module::{mod_name}".encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(self.plm_dim).astype(np.float32)
            vec /= np.linalg.norm(vec) + 1e-8
            centroids[mod_name] = vec
        return centroids

    def _fallback_embedding(self, canonical_name: str) -> np.ndarray:
        """Biologically structured deterministic fallback when ESM-2 cache is absent."""
        seed = int(hashlib.sha256(f"marker::{canonical_name}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(self.plm_dim).astype(np.float32)
        noise /= np.linalg.norm(noise) + 1e-8

        for mod_name, members in BIOLOGICAL_MODULES.items():
            if canonical_name in members:
                vec = 0.75 * self._module_centroids[mod_name] + 0.25 * noise
                vec /= np.linalg.norm(vec) + 1e-8
                return vec.astype(np.float32)
        return noise.astype(np.float32)

    def load_esm2_npz(self, npz_path: str | Path) -> int:
        """Load precomputed ESM-2 embeddings saved by scripts/precompute_esm2.py."""
        p = Path(npz_path)
        if not p.exists():
            raise FileNotFoundError(f"ESM-2 embedding cache not found: {p}")
        data = np.load(p, allow_pickle=False)
        loaded = 0
        for key in data.files:
            canon = canonicalize_marker(key)
            vec = np.asarray(data[key], dtype=np.float32).reshape(-1)
            if vec.shape[0] != self.plm_dim:
                raise ValueError(
                    f"ESM-2 dim mismatch for {canon}: expected {self.plm_dim}, got {vec.shape[0]}"
                )
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            self.add_marker(canon, embedding=vec)
            loaded += 1
        return loaded

    def add_marker(self, name: str, embedding: np.ndarray | None = None) -> int:
        canon = canonicalize_marker(name)
        if canon not in self.marker_to_id:
            idx = len(self.id_to_marker)
            self.marker_to_id[canon] = idx
            self.id_to_marker.append(canon)
        if embedding is not None:
            self._embeddings[canon] = np.asarray(embedding, dtype=np.float32)
        elif canon not in self._embeddings:
            self._embeddings[canon] = self._fallback_embedding(canon)
        return self.marker_to_id[canon]

    def register_many(self, names: Iterable[str]) -> list[int]:
        return [self.add_marker(n) for n in names]

    def encode_markers(self, names: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return (marker_ids [M], marker_plm_embeddings [M, plm_dim])."""
        ids: list[int] = []
        embs: list[np.ndarray] = []
        for raw in names:
            idx = self.add_marker(raw)
            canon = self.id_to_marker[idx]
            ids.append(idx)
            embs.append(self._embeddings[canon])
        return np.asarray(ids, dtype=np.int64), np.stack(embs, axis=0).astype(np.float32)

    def embedding_matrix(self) -> "torch.Tensor":
        import torch

        rows = [self._embeddings[m] for m in self.id_to_marker]
        return torch.from_numpy(np.stack(rows, axis=0))

    def __len__(self) -> int:
        return len(self.id_to_marker)
