#!/usr/bin/env python3
"""Download/prepare 1000 Genomes Phase 3 chr22 as a STRE genotype matrix."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_genotype.kgp import KGP_CHR_URLS, KGP_PANEL_URL, prepare_1000g_matrix


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare 1000G Phase 3 chr22 genotype matrix for STRE.")
    p.add_argument("--raw-dir", default="data/1000g/raw")
    p.add_argument("--processed-dir", default="data/1000g/processed")
    p.add_argument("--chrom", default="22")
    p.add_argument("--download", action="store_true")
    p.add_argument("--overwrite-download", action="store_true")
    p.add_argument("--max-individuals", type=int, default=500)
    p.add_argument("--max-snps", type=int, default=5000)
    p.add_argument("--min-maf", type=float, default=0.01)
    p.add_argument("--max-snp-missing", type=float, default=0.02)
    p.add_argument("--max-individual-missing", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--superpops", default=None, help="Optional comma-separated superpop filter, e.g. EUR,AFR.")
    return p


def main() -> int:
    args = parser().parse_args()
    superpops = [x.strip() for x in args.superpops.split(",")] if args.superpops else None
    print(f"1000G panel URL: {KGP_PANEL_URL}")
    print(f"1000G chr{args.chrom} URL: {KGP_CHR_URLS[str(args.chrom)]}")
    result = prepare_1000g_matrix(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        chrom=args.chrom,
        download=args.download,
        overwrite_download=args.overwrite_download,
        max_individuals=args.max_individuals,
        max_snps=args.max_snps,
        min_maf=args.min_maf,
        max_snp_missing=args.max_snp_missing,
        max_individual_missing=args.max_individual_missing,
        seed=args.seed,
        superpops=superpops,
    )
    print(f"Matrix: {result.matrix_path}")
    print(f"Variants: {result.variants_path}")
    print(f"Samples: {result.samples_path}")
    print(f"Reference AF: {result.reference_af_path}")
    print(f"Metadata: {result.metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
