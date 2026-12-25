#!/usr/bin/env python3
"""Fetch real human UniProt protein sequences for all 136 canonical markers and compute ESM-2 embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

# Complete canonical spatial proteomics symbol -> official human HGNC gene symbol mapping
CANONICAL_TO_HGNC: dict[str, str] = {
    "ADEFENSIN5": "DEFA5",
    "CATHEPSIND": "CTSD",
    "CD10": "MME",
    "CD117": "KIT",
    "CD11B": "ITGAM",
    "CD11C": "ITGAX",
    "CD127": "IL7R",
    "CD138": "SDC1",
    "CD146": "MCAM",
    "CD15": "FUT4",
    "CD16": "FCGR3A",
    "CD161": "KLRB1",
    "CD162": "SELPLG",
    "CD20": "MS4A1",
    "CD206": "MRC1",
    "CD21": "CR2",
    "CD25": "IL2RA",
    "CD3": "CD3E",
    "CD30": "TNFRSF8",
    "CD303": "CLEC4C",
    "CD31": "PECAM1",
    "CD39": "ENTPD1",
    "CD45": "PTPRC",
    "CD45RA": "PTPRC",
    "CD45RO": "PTPRC",
    "CD49A": "ITGA1",
    "CD49F": "ITGA6",
    "CD56": "NCAM1",
    "CD57": "B3GAT1",
    "CD62L": "SELL",
    "CD66": "CEACAM8",
    "CD71": "TFRC",
    "CD73": "NT5E",
    "CD90": "THY1",
    "COL1": "COL1A1",
    "COL4": "COL4A1",
    "CPARP": "PARP1",
    "DESMIN": "DES",
    "ECAD": "CDH1",
    "FSP1": "S100A4",
    "H3": "H3C1",
    "HLADR": "HLA-DRA",
    "HLA_ABC": "HLA-A",
    "IBA1": "AIF1",
    "KI67": "MKI67",
    "LAMINABC": "LMNA",
    "NAKATPASE": "ATP1A1",
    "OX40": "TNFRSF4",
    "P21": "CDKN1A",
    "PANCK": "KRT8",
    "PD1": "PDCD1",
    "PDL1": "CD274",
    "PH2AX": "H2AX",
    "PNAD": "CHST4",
    "PU1": "SPI1",
    "SMA": "ACTA2",
    "SURVIVIN": "BIRC5",
    "SYNAPTOPHYSIN": "SYP",
    "TBET": "TBX21",
    "TIM3": "HAVCR2",
    "VISTA": "VSIR",
    "KRT8_18": "KRT8",
    "CK5": "KRT5",
    "CK7": "KRT7",
    "CK14": "KRT14",
    "CK19": "KRT19",
    "ER": "ESR1",
    "PR": "PGR",
    "HER2": "ERBB2",
    "PERK": "MAPK1",
    "PS6": "RPS6",
    "PMTOR": "MTOR",
    "PHH3": "H3C1",
    "CCASP3": "CASP3",
    "CD31_VWF": "PECAM1",
    "H3K27ME3": "H3C1",
    "GITR": "TNFRSF18",
    "CAV1": "CAV1",
}


def fetch_uniprot_sequence(gene: str) -> str | None:
    """Query reviewed human Swiss-Prot canonical sequence via UniProt REST API."""
    query = urllib.parse.quote(f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true")
    url = f"https://rest.uniprot.org/uniprotkb/search?query={query}&format=json&size=1"
    req = urllib.request.Request(url, headers={"User-Agent": "SpatialCLKD/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        results = data.get("results", [])
        if results:
            return results[0]["sequence"]["value"]
    except Exception:
        pass
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build real ESM-2 640-d marker embedding cache.")
    parser.add_argument(
        "--shards-index",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/shards/shards_index.json",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="facebook/esm2_t30_150M_UR50D",
    )
    parser.add_argument(
        "--out-npz",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/esm2_real_640d.npz",
    )
    parser.add_argument(
        "--seq-cache",
        type=str,
        default="/home/rizwanqureshi12/foundation_model/cache/uniprot_sequences.json",
    )
    parser.add_argument(
        "--extra-markers",
        type=str,
        nargs="*",
        default=[],
        help="Additional canonical markers to encode and append to the existing ESM-2 cache.",
    )
    parser.add_argument(
        "--base-npz",
        type=str,
        default="",
        help="Optional existing ESM-2 .npz to preserve verbatim and only compute missing markers.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    args = parser.parse_args()

    idx = json.loads(Path(args.shards_index).read_text(encoding="utf-8"))
    markers = sorted({m for c in idx["cohorts"].values() for m in c["markers"]} | set(args.extra_markers))
    print(f"Found {len(markers)} unique canonical markers.")

    embeddings: dict[str, np.ndarray] = {}
    if args.base_npz and Path(args.base_npz).exists():
        base_data = np.load(args.base_npz, allow_pickle=False)
        for k in base_data.files:
            embeddings[k] = np.asarray(base_data[k], dtype=np.float32)
        print(f"Loaded {len(embeddings)} existing embeddings from {args.base_npz}")

    to_compute = [m for m in markers if m not in embeddings]
    print(f"Need to compute ESM-2 for {len(to_compute)} markers: {to_compute}")

    seq_cache_path = Path(args.seq_cache)
    seq_cache_path.parent.mkdir(parents=True, exist_ok=True)
    seqs: dict[str, str] = (
        json.loads(seq_cache_path.read_text(encoding="utf-8")) if seq_cache_path.exists() else {}
    )

    missing = []
    for m in to_compute:
        if m in seqs and seqs[m]:
            continue
        hgnc = CANONICAL_TO_HGNC.get(m, m)
        seq = fetch_uniprot_sequence(hgnc)
        if seq:
            seqs[m] = seq
        else:
            missing.append((m, hgnc))
        time.sleep(0.08)

    seq_cache_path.write_text(json.dumps(seqs, indent=2), encoding="utf-8")
    print(f"Fetched UniProt sequences for targets: {sum(1 for m in to_compute if m in seqs)}/{len(to_compute)} (missing: {missing})")

    if to_compute:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if args.device == "cpu":
            device = torch.device("cpu")
        elif args.device == "cuda":
            device = torch.device("cuda")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading {args.model_name} on {device}...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModel.from_pretrained(args.model_name).to(device).eval()

        with torch.no_grad():
            for m in sorted(to_compute):
                seq = seqs.get(m)
                if not seq:
                    continue
                inputs = tokenizer(seq[:1022], return_tensors="pt", truncation=True, max_length=1024).to(device)
                out = model(**inputs)
                vec = out.last_hidden_state[0, 1:-1].mean(dim=0).float().cpu().numpy()
                vec = vec / (np.linalg.norm(vec) + 1e-8)
                embeddings[m] = vec.astype(np.float32)

    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **embeddings)
    print(f"Saved {len(embeddings)} real ESM-2 embeddings ({next(iter(embeddings.values())).shape[0]}-d) to {out_path}")


if __name__ == "__main__":
    main()
