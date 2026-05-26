#!/usr/bin/env python3
"""Run full STRE benchmark on a prepared 1000G genotype matrix."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_genotype.stre_benchmark import DEFAULT_CORRUPTIONS, GenotypeSTREConfig, run_1000g_stre_experiment


def _floats(value: str):
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def _ints(value: str):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _strings(value: str):
    return [x.strip() for x in value.split(",") if x.strip()]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run 1000G real-genotype STRE benchmark.")
    p.add_argument("--genotype-matrix", required=True)
    p.add_argument("--variants", required=True)
    p.add_argument("--samples", required=True)
    p.add_argument("--out", default="outputs/1000g_stre")
    p.add_argument("--phenotype-mode", choices=["simulated", "population"], default="simulated")
    p.add_argument("--case-superpop", default="EUR")
    p.add_argument("--control-superpop", default="AFR")
    p.add_argument("--n-causal", type=int, default=20)
    p.add_argument("--causal-beta", type=float, default=0.8)
    p.add_argument("--target-prevalence", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=5e-8)
    p.add_argument("--top-k", type=int, default=200)
    p.add_argument("--min-reported", type=int, default=50)
    p.add_argument("--epsilons", default="0.1,0.5,1.0,5.0")
    p.add_argument("--T", default="100,500")
    p.add_argument("--seeds", default="11,22,33")
    p.add_argument("--corruptions", default=",".join(DEFAULT_CORRUPTIONS))
    p.add_argument("--corruption-fraction", type=float, default=0.10)
    p.add_argument("--chi-square-shift-factor", type=float, default=1.20)
    p.add_argument("--re-mode", choices=["proxy", "exact", "off"], default="proxy")
    p.add_argument("--maf-threshold", type=float, default=0.15)
    p.add_argument("--summary-consistency-tol", type=float, default=0.20)
    p.add_argument("--dp-alpha", type=float, default=0.05)
    p.add_argument("--run-mia", action="store_true")
    return p


def main() -> int:
    args = parser().parse_args()
    config = GenotypeSTREConfig(
        genotype_matrix=args.genotype_matrix,
        variants_tsv=args.variants,
        samples_tsv=args.samples,
        output_dir=args.out,
        phenotype_mode=args.phenotype_mode,
        case_superpop=args.case_superpop,
        control_superpop=args.control_superpop,
        n_causal=args.n_causal,
        causal_beta=args.causal_beta,
        target_prevalence=args.target_prevalence,
        alpha=args.alpha,
        top_k=args.top_k,
        min_reported=args.min_reported,
        epsilons=_floats(args.epsilons),
        t_values=_ints(args.T),
        seeds=_ints(args.seeds),
        corruptions=_strings(args.corruptions),
        corruption_fraction=args.corruption_fraction,
        chi_square_shift_factor=args.chi_square_shift_factor,
        re_mode=args.re_mode,
        maf_threshold=args.maf_threshold,
        summary_consistency_tol=args.summary_consistency_tol,
        dp_alpha=args.dp_alpha,
        run_mia=args.run_mia,
    )
    result = run_1000g_stre_experiment(config)
    print(f"Metrics: {result['metrics']}")
    print(f"README: {result['readme']}")
    print(f"Phenotype metadata: {result['phenotype_metadata']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
