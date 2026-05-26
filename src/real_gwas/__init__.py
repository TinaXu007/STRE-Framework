"""
Real GWAS summary-statistics experiments for STRE.

The modules in this package add a public summary-statistics input path on top of
the original STRE toy genotype-matrix experiments. They support large gzipped
TSV files, allele/frequency harmonization, real-data corruption experiments,
QC-tool exports, and scalability metrics.
"""

from .ingestion import iter_sumstats, read_sumstats, standardize_sumstats
from .harmonization import HarmonizationResult, harmonize_sumstats
from .corruption import apply_corruption
from .experiments import run_real_gwas_experiment

__all__ = [
    "iter_sumstats",
    "read_sumstats",
    "standardize_sumstats",
    "HarmonizationResult",
    "harmonize_sumstats",
    "apply_corruption",
    "run_real_gwas_experiment",
]
