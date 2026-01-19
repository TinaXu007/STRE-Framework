"""
GWAS Validation Pipeline

This module wraps the actual implementation from GWAS_Validation_Pipeline.py.
It provides a clean interface for the PROVGEN -> Cut-Off Estimation -> REGenOV pipeline.

IMPORTANT: This module delegates to the actual implementation in the root directory.
Do NOT use estimated/heuristic values - all computations use real Monte Carlo
simulations and actual REGenOV grid search.

Pipeline Flow:
1. PROVGEN Validation: Compute GWAS on DP-protected data
2. Triage: Classify SNPs as Big-Error, PROVGEN_Trusted, or Grey
3. REGenOV Validation: Reverse engineer Grey SNPs
4. Final: Combine results into Trusted vs Flagged
"""

import sys
from pathlib import Path

# Add parent directory to path to import the actual implementation
_root_dir = Path(__file__).parent.parent.parent
if str(_root_dir) not in sys.path:
    sys.path.insert(0, str(_root_dir))

# Import the actual implementation from root
from GWAS_Validation_Pipeline import (
    # Main pipeline function
    run_full_validation_pipeline,

    # Helper functions
    get_maf,
    get_maf_from_data,
    compute_chi2_stat,
    compute_chi2_stat_from_data,
    get_genotype_counts,
    calc_chi_pvalues,

    # Randomized response functions
    randomized_response,
    apply_randomized_response_to_cases,

    # Simulation functions
    simulate_chi2_with_confidence,
    simulate_expected_retention,

    # Classification functions
    check_retention_rate,
    classify_snp,
    evaluate_snps,

    # REGenOV validation
    run_regenov_validation,

    # Deprecated functions (for backward compatibility)
    evaluate_snps_for_regenov,
    should_use_regenov,
)

# Import metrics from local module
from .metrics import DetectionMetrics

__all__ = [
    # Main pipeline
    'run_full_validation_pipeline',

    # Helper functions
    'get_maf',
    'get_maf_from_data',
    'compute_chi2_stat',
    'compute_chi2_stat_from_data',
    'get_genotype_counts',
    'calc_chi_pvalues',

    # Randomized response
    'randomized_response',
    'apply_randomized_response_to_cases',

    # Simulation
    'simulate_chi2_with_confidence',
    'simulate_expected_retention',

    # Classification
    'check_retention_rate',
    'classify_snp',
    'evaluate_snps',

    # REGenOV
    'run_regenov_validation',

    # Metrics
    'DetectionMetrics',
]
