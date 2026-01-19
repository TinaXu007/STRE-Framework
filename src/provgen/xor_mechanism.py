"""
XOR Mechanism for Differential Privacy in Genomic Data

This module implements the XOR-based perturbation mechanism that provides
differential privacy guarantees while preserving data utility for GWAS analysis.

Key Functions:
- randomized_response: Apply randomized response to SNP values
- apply_xor_perturbation: Apply XOR perturbation to entire genotype matrix
- compute_privacy_budget: Calculate effective privacy budget
"""

import numpy as np
from typing import Tuple, Optional


def randomized_response(snp_values: np.ndarray, epsilon: float) -> np.ndarray:
    """
    Apply randomized response to SNP values for differential privacy.

    The randomized response mechanism perturbs each genotype value (0, 1, or 2)
    with probability that depends on the privacy parameter epsilon.

    Args:
        snp_values: Array of SNP values (0, 1, or 2)
        epsilon: Privacy parameter (higher = less privacy, more utility)

    Returns:
        Perturbed SNP values

    Privacy Guarantee:
        For any two genotypes g and g', the probability ratio is bounded:
        exp(-epsilon) <= P(output|g) / P(output|g') <= exp(epsilon)
    """
    p_keep = np.exp(epsilon) / (np.exp(epsilon) + 2)

    noisy_snp = np.zeros_like(snp_values)
    for i, val in enumerate(snp_values):
        if np.random.random() < p_keep:
            noisy_snp[i] = val
        else:
            # Uniformly choose from the other two values
            other_vals = [v for v in [0, 1, 2] if v != val]
            noisy_snp[i] = np.random.choice(other_vals)

    return noisy_snp


def apply_xor_perturbation(genotype_matrix: np.ndarray,
                           epsilon: float,
                           seed: Optional[int] = None) -> np.ndarray:
    """
    Apply XOR perturbation to entire genotype matrix.

    This applies the randomized response mechanism to each SNP column
    independently, providing per-SNP differential privacy.

    Args:
        genotype_matrix: 2D array of shape (n_samples, n_snps) with values in {0, 1, 2}
        epsilon: Privacy parameter per SNP
        seed: Optional random seed for reproducibility

    Returns:
        Perturbed genotype matrix
    """
    if seed is not None:
        np.random.seed(seed)

    n_samples, n_snps = genotype_matrix.shape
    perturbed_matrix = np.zeros_like(genotype_matrix)

    for j in range(n_snps):
        perturbed_matrix[:, j] = randomized_response(genotype_matrix[:, j], epsilon)

    return perturbed_matrix


def compute_privacy_budget(effective_epsilon: float, n_snps: int) -> float:
    """
    Compute total privacy budget from effective per-SNP epsilon.

    By composition theorem, the total privacy budget is the sum of
    per-SNP epsilon values.

    Args:
        effective_epsilon: Per-SNP privacy parameter
        n_snps: Number of SNPs

    Returns:
        Total privacy budget (epsilon_total)

    Note:
        For GWAS validation, the effective_epsilon is what matters for
        utility, while total_epsilon provides the overall privacy guarantee.
    """
    return effective_epsilon * n_snps


def compute_expected_retention(epsilon: float, alpha: float = 0.05) -> float:
    """
    Estimate expected SNP retention rate for given epsilon.

    This provides a heuristic estimate of how many significant SNPs
    will remain significant after DP perturbation.

    Args:
        epsilon: Per-SNP privacy parameter
        alpha: Significance threshold

    Returns:
        Estimated retention rate (0 to 1)
    """
    # Heuristic based on empirical observations
    # Higher epsilon = better retention
    if epsilon >= 10:
        return 0.95
    elif epsilon >= 1:
        return 0.75 + 0.02 * epsilon
    elif epsilon >= 0.1:
        return 0.5 + 0.25 * epsilon
    else:
        return 0.3 + 2 * epsilon
