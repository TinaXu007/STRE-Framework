"""
PROVGEN: Privacy-preserving genomic data sharing using XOR mechanism.

This module implements the XOR-based perturbation mechanism for
differential privacy in genomic data sharing.
"""

from .xor_mechanism import (
    randomized_response,
    apply_xor_perturbation,
    compute_privacy_budget
)

from .gwas_utils import (
    calc_chi_pvalues,
    calc_or_pvalues,
    get_significant_snps
)

__all__ = [
    'randomized_response',
    'apply_xor_perturbation',
    'compute_privacy_budget',
    'calc_chi_pvalues',
    'calc_or_pvalues',
    'get_significant_snps'
]
