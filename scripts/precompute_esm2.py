#!/usr/bin/env python3
"""Precompute and cache ESM-2 protein marker embeddings once (0 VRAM during training)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd.data.marker_vocab import canonicalize_marker


def load_sequences(csv_path: Path) -> dict[str, str]:
    """Read CSV with columns `marker,sequence` (e.g., from UniProt canonical sequences)."""
    seqs: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            m = canonicalize_marker(row["marker"])
            seq = row["sequence"].strip().upper()
            if seq:
                seqs[m] = seq
    return seqs


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute ESM-2 marker embeddings to .npz cache.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to datasets_manifest.json.")
    parser.add_argument(
        "--sequences-csv",
        type=str,
        required=True,
        help="CSV mapping `marker,sequence` (canonical UniProt amino-acid sequences).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="facebook/esm2_t30_150M_UR50D",
        help="Hugging Face ESM-2 checkpoint (default 640-d matching VirTues).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/esm2_marker_embeddings.npz",
        help="Output .npz cache file.",
    )
    parser.add_argument("--max-length", type=int, default=1022)
    args = parser.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    with Path(args.manifest).open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    needed_markers = sorted(
        {
            canonicalize_marker(m)
            for ds in manifest.get("datasets", [])
            for m in ds.get("markers", [])
        }
    )
    seqs = load_sequences(Path(args.sequences_csv))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device).eval()

    embeddings: dict[str, np.ndarray] = {}
    missing: list[str] = []

    with torch.no_grad():
        for marker in needed_markers:
            seq = seqs.get(marker)
            if not seq:
                missing.append(marker)
                continue
            inputs = tokenizer(
                seq[: args.max_length],
                return_tensors="pt",
                truncation=True,
                max_length=args.max_length + 2,
            ).to(device)
            out = model(**inputs)
            # Mean-pool residue tokens (excluding BOS/EOS)
            hidden = out.last_hidden_state[0, 1:-1]
            vec = hidden.mean(dim=0).float().cpu().numpy()
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            embeddings[marker] = vec.astype(np.float32)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **embeddings)
    print(f"Saved {len(embeddings)} ESM-2 marker embeddings to {out_path}")
    if missing:
        print(f"Warning: {len(missing)} markers missing from {args.sequences_csv}: {missing[:20]}")


if __name__ == "__main__":
    main()
