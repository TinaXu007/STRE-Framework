"""
REGenOV Reverse Engineering Algorithm

Main functions for reverse engineering case genotype counts from
reported chi-square statistics and validating against reported MAF.
"""

import numpy as np
import math
from typing import List, Tuple, Dict, Optional

from .grid_search import (
    calc_chi2_for_case,
    calc_odds_for_case,
    recursive_search,
    mc_find_outer_points
)


def get_maf_from_row(case_row: Tuple[int, int, int]) -> float:
    """Compute Minor Allele Frequency (MAF) from genotype counts."""
    total_alleles = sum(case_row) * 2
    if total_alleles == 0:
        return 0.0
    return (case_row[2] * 2 + case_row[1]) / total_alleles


def round_float(value: float, decimal_digits: int) -> float:
    """Round a float to specified decimal digits."""
    return round(value, decimal_digits)


def find_target_region_and_search(n_mc_samples: int,
                                   n_case: int,
                                   control_row: List[int],
                                   target_value: float,
                                   gwas_method_type: str = 'chi2',
                                   d: float = 5,
                                   t: int = 5,
                                   tol: float = 1e-6,
                                   pseudocount: float = 0.5,
                                   find_all: bool = False,
                                   debug: bool = False) -> List[Tuple]:
    """
    Main REGenOV function: find case rows that produce the target statistic.

    Args:
        n_mc_samples: Number of Monte Carlo samples
        n_case: Total number of cases
        control_row: Control genotype counts
        target_value: Target chi-square or odds ratio
        gwas_method_type: 'chi2' or 'odds'
        d: Distance threshold for Monte Carlo
        t: Threshold for grid search
        tol: Tolerance for matching
        find_all: If True, find all matching case rows

    Returns:
        List of (case_row, stat_value) tuples
    """
    exact_matches = []

    # Select GWAS method
    if gwas_method_type == 'chi2':
        gwas_method = calc_chi2_for_case
    elif gwas_method_type == 'odds':
        gwas_method = calc_odds_for_case
    else:
        raise ValueError(f"Invalid GWAS method type: {gwas_method_type}")

    # Step 1: Monte Carlo sampling to find bounding region
    outer_points = mc_find_outer_points(
        n_mc_samples, (0, n_case), (0, n_case),
        n_case, control_row, target_value, d, gwas_method, pseudocount
    )

    if not outer_points:
        # No points found - search with larger d
        outer_points = mc_find_outer_points(
            n_mc_samples * 2, (0, n_case), (0, n_case),
            n_case, control_row, target_value, d * 3, gwas_method, pseudocount
        )

    if not outer_points:
        # Still no points - try even larger d
        outer_points = mc_find_outer_points(
            n_mc_samples * 3, (0, n_case), (0, n_case),
            n_case, control_row, target_value, d * 10, gwas_method, pseudocount
        )

    if not outer_points:
        # Last resort - do full grid search
        recursive_search(0, 0, n_case, n_case, n_case, control_row, target_value,
                        gwas_method, tol, find_all, pseudocount, t, exact_matches)
        return exact_matches

    # Step 2: Compute bounding box from outer points
    xs = [p[0] for p in outer_points]
    ys = [p[1] for p in outer_points]
    margin = max(10, (max(xs) - min(xs)) // 2, (max(ys) - min(ys)) // 2)
    min_x, max_x = max(0, min(xs) - margin), min(n_case, max(xs) + margin)
    min_y, max_y = max(0, min(ys) - margin), min(n_case, max(ys) + margin)

    # Step 3: Recursive search within bounding box
    recursive_search(min_x, min_y, max_x, max_y, n_case, control_row, target_value,
                    gwas_method, tol, find_all, pseudocount, t, exact_matches)

    return exact_matches


def get_best_guess(guesses: List[Tuple],
                   target_maf: float) -> Tuple[float, Optional[Tuple[int, int, int]]]:
    """
    Find the case row with MAF closest to target MAF.

    Args:
        guesses: List of (case_row, stat_value) tuples
        target_maf: Target MAF to match

    Returns:
        (min_maf_diff, best_case_row)
    """
    best_guess = None
    min_maf_diff = math.inf

    for case_row, stat_value in guesses:
        reconstructed_maf = get_maf_from_row(case_row)
        maf_diff = abs(reconstructed_maf - target_maf)

        if maf_diff < min_maf_diff:
            min_maf_diff = maf_diff
            best_guess = case_row

    return min_maf_diff, best_guess


def validate_single_snp(reported_chi2: float,
                        true_maf: float,
                        control_row: List[int],
                        n_cases: int,
                        gwas_method_type: str = 'chi2',
                        decimal_digits: int = 6,
                        maf_threshold: float = 0.05) -> Dict:
    """
    Run REGenOV validation on a single SNP.

    This is the core REGenOV algorithm:
    1. Reconstruct case row from reported chi-square using grid search
    2. Compute MAF from reconstructed case row
    3. Compare reconstructed MAF vs true MAF
    4. If delta-MAF > threshold -> Error detected (FLAGGED)

    Args:
        reported_chi2: Reported chi-square statistic
        true_maf: True (reported) MAF value
        control_row: Control genotype counts
        n_cases: Number of cases
        gwas_method_type: 'chi2' or 'odds'
        decimal_digits: Precision for chi2 matching
        maf_threshold: Maximum acceptable delta-MAF

    Returns:
        Dict with 'is_flagged', 'delta_maf', 'reconstructed_maf', 'matches'
    """
    tol = 10 ** -(decimal_digits - 1) * 0.5
    target_value = round_float(reported_chi2, decimal_digits)

    # Run grid search
    matches = find_target_region_and_search(
        n_mc_samples=max(1000, n_cases * 10),
        n_case=n_cases,
        control_row=control_row,
        target_value=target_value,
        gwas_method_type=gwas_method_type,
        d=max(5, reported_chi2 * 0.1),
        t=5,
        tol=tol,
        find_all=True
    )

    if not matches:
        # No matching case row found - error detected
        return {
            'is_flagged': True,
            'delta_maf': None,
            'reconstructed_maf': None,
            'matches': [],
            'note': 'No matching case row found'
        }

    # Get best matching case row
    delta_maf, best_guess = get_best_guess(matches, true_maf)
    reconstructed_maf = get_maf_from_row(best_guess) if best_guess else None

    # Detection: delta-MAF > threshold means error detected
    is_flagged = delta_maf > maf_threshold

    return {
        'is_flagged': is_flagged,
        'delta_maf': delta_maf,
        'reconstructed_maf': reconstructed_maf,
        'best_guess': best_guess,
        'matches': matches
    }
