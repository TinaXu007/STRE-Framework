#!/usr/bin/env python3
"""Run real GWAS summary-statistics experiments for STRE."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from real_gwas.experiments import DEFAULT_CORRUPTIONS, DEFAULT_GREY_RATES, RealGWASConfig, run_real_gwas_experiment


def _parse_subset_sizes(value: str):
    sizes = []
    for part in value.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part == "full":
            sizes.append(None)
        else:
            sizes.append(int(part.replace("_", "")))
    return sizes


def _parse_float_list(value: str):
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def _parse_str_list(value: str):
    return [part.strip() for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run STRE real-data GWAS summary-statistics corruption and scalability experiments."
    )
    parser.add_argument("--sumstats", required=True, help="GWAS summary-statistics TSV/CSV, optionally gzipped.")
    parser.add_argument("--reference-af", default=None, help="1000 Genomes/gnomAD/custom allele-frequency TSV/CSV.")
    parser.add_argument("--provider", default="auto", help="Input provider hint: auto, gwas_catalog, opengwas, neale.")
    parser.add_argument("--reference-provider", default="auto", help="Reference allele-frequency provider hint.")
    parser.add_argument("--out", default="outputs/real_gwas", help="Output directory.")
    parser.add_argument(
        "--subset-sizes",
        default="1000,10000,50000,100000,full",
        help="Comma-separated SNP subset sizes; use 'full' for all harmonized SNPs.",
    )
    parser.add_argument(
        "--grey-rates",
        default=",".join(str(x) for x in DEFAULT_GREY_RATES),
        help="Comma-separated selective reverse-engineering Grey-set rates.",
    )
    parser.add_argument(
        "--corruptions",
        default=",".join(DEFAULT_CORRUPTIONS),
        help="Comma-separated corruption operators to run.",
    )
    parser.add_argument("--chunksize", type=int, default=1_000_000, help="Rows per pandas read chunk.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap for debugging/smoke tests.")
    parser.add_argument("--corruption-fraction", type=float, default=0.05, help="Fraction of rows corrupted per operator.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--regenov-mode",
        choices=["proxy", "exact", "off"],
        default="proxy",
        help="Reverse-engineering mode. Use exact only for feasible SNP/sample sizes.",
    )
    parser.add_argument("--exact-limit", type=int, default=None, help="Optional exact REGenOV SNP cap per strategy.")
    parser.add_argument("--default-cases", type=int, default=5_000, help="Fallback case count when summary stats lack N cases.")
    parser.add_argument("--default-controls", type=int, default=5_000, help="Fallback control count when missing.")
    parser.add_argument("--freq-tolerance", type=float, default=0.15, help="Reference EAF mismatch threshold.")
    parser.add_argument("--maf-threshold", type=float, default=0.05, help="RE delta-MAF flagging threshold.")
    parser.add_argument("--chi-relative-tolerance", type=float, default=0.10, help="beta/se vs p chi-square mismatch threshold.")
    parser.add_argument("--export-qc", action="store_true", help="Export MungeSumstats/CheckSumStats/DENTIST files.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip plot generation.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = RealGWASConfig(
        sumstats_path=args.sumstats,
        reference_af_path=args.reference_af,
        provider=args.provider,
        reference_provider=args.reference_provider,
        output_dir=args.out,
        subset_sizes=_parse_subset_sizes(args.subset_sizes),
        grey_rates=_parse_float_list(args.grey_rates),
        corruptions=_parse_str_list(args.corruptions),
        chunksize=args.chunksize,
        max_rows=args.max_rows,
        corruption_fraction=args.corruption_fraction,
        seed=args.seed,
        regenov_mode=args.regenov_mode,
        exact_limit=args.exact_limit,
        default_cases=args.default_cases,
        default_controls=args.default_controls,
        freq_tolerance=args.freq_tolerance,
        maf_threshold=args.maf_threshold,
        chi_relative_tolerance=args.chi_relative_tolerance,
        export_qc=args.export_qc,
        make_plots=not args.skip_plots,
    )
    outputs = run_real_gwas_experiment(config)
    print("Real GWAS experiment complete")
    print(f"Metrics: {outputs['metrics_csv']}")
    print(f"Harmonized clean summary stats: {outputs['harmonized_clean']}")
    print(f"Harmonization report: {outputs['harmonization_report']}")
    if outputs.get("qc_dir"):
        print(f"QC exports: {outputs['qc_dir']}")
    for path in outputs.get("plot_paths", []):
        print(f"Plot: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
