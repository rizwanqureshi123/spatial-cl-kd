#!/usr/bin/env python3
"""Minimal 10-line inference quickstart for SpatialCL-KD on any spatial proteomics .h5ad file."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_kd import SpatialCLKDPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode cells & zero-shot impute proteins with SpatialCL-KD.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to SpatialCL-KD checkpoint (.pt).")
    parser.add_argument("--esm2-cache", type=str, required=True, help="Path to esm2_real_640d.npz.")
    parser.add_argument("--h5ad", type=str, required=True, help="Path to a single-cell spatial proteomics .h5ad.")
    parser.add_argument(
        "--query-markers",
        nargs="+",
        default=["CD3", "CD8A", "FOXP3", "PD1", "PDL1", "PANCK", "SMA"],
        help="Target markers to impute zero-shot.",
    )
    parser.add_argument("--max-cells", type=int, default=2000)
    args = parser.parse_args()

    pipe = SpatialCLKDPipeline.from_pretrained(args.checkpoint, esm2_cache=args.esm2_cache)
    encoded = pipe.encode_h5ad(args.h5ad, max_cells=args.max_cells)
    imputed = pipe.impute_markers(args.h5ad, query_markers=args.query_markers, max_cells=args.max_cells)

    print(f"Encoded {args.h5ad}:")
    print(f"  center_embed shape : {encoded['center_embed'].shape}")
    print(f"  niche_embed shape  : {encoded['niche_embed'].shape}")
    print(f"  observed markers   : {len(encoded['markers'])}")
    print("Zero-shot imputed marker summary (mean ± std):")
    for m, vals in imputed.items():
        print(f"  {m:<10} mean={vals.mean():.3f}  std={vals.std():.3f}")


if __name__ == "__main__":
    main()
