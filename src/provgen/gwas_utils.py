"""
GWAS Utility Functions

Helper functions for computing GWAS statistics including chi-square tests,
odds ratios, and significance thresholds.
"""

import numpy as np
import math
import warnings
from collections import Counter
from scipy.stats import chi2_contingency, norm
from typing import Dict, List, Tuple, Optional


def count_genotypes(records: np.ndarray) -> Tuple[int, int, int]:
    """Count occurrences of each genotype (0, 1, 2) in a SNP column."""
    count_dict = Counter(records)
    return count_dict[0], count_dict[1], count_dict[2]


def get_genotype_counts(snp_column: np.ndarray) -> List[int]:
    """Get genotype counts [count_0, count_1, count_2] from SNP column."""
    counts = Counter(snp_column)
    return [counts.get(0, 0), counts.get(1, 0), counts.get(2, 0)]


def get_maf(case_row: List[int]) -> float:
    """
    Compute Minor Allele Frequency (MAF) from genotype counts.

    Args:
        case_row: [count_0, count_1, count_2] genotype counts

    Returns:
        Minor Allele Frequency (0 to 0.5)
    """
    total_alleles = sum(case_row) * 2
    if total_alleles == 0:
        return 0.0
    maf = (case_row[2] * 2 + case_row[1]) / total_alleles
    return min(maf, 1 - maf)  # Return minor allele frequency


def calc_chi_pvalues(matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
    """
    Calculate chi-square p-values for each column (SNP) between two matrices.

    Args:
        matrix_a: Case genotype matrix (n_cases x n_snps)
        matrix_b: Control genotype matrix (n_controls x n_snps)

    Returns:
        Array of p-values, one per SNP
    """
    if matrix_a is None or matrix_b is None:
        raise ValueError("Input matrices cannot be None")
    if matrix_a.ndim != 2 or matrix_b.ndim != 2:
        raise ValueError(f"Matrices must be 2D")
    if matrix_a.shape[1] != matrix_b.shape[1]:
        raise ValueError(f"Matrices must have same number of columns")

    p_values = []
    for j in range(matrix_a.shape[1]):
        case_count = count_genotypes(matrix_a[:, j])
        ctrl_count = count_genotypes(matrix_b[:, j])

        cont_table = [[], []]
        for cs, ct in zip(case_count, ctrl_count):
            if cs != 0 or ct != 0:
                cont_table[0].append(cs)
                cont_table[1].append(ct)

        try:
            cont_array = np.array(cont_table)
            if cont_array.size == 0 or cont_array.shape[1] < 2:
                p_values.append(1.0)
                continue
            if np.all(cont_array == 0):
                p_values.append(1.0)
                continue

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                chi2, p_value, _, _ = chi2_contingency(cont_array)

            if np.isnan(p_value) or np.isinf(p_value):
                p_values.append(1.0)
            else:
                p_values.append(p_value)

        except (ValueError, Exception):
            p_values.append(1.0)

    return np.array(p_values)


def calc_or_pvalues(matrix_a: np.ndarray, matrix_b: np.ndarray) -> np.ndarray:
    """
    Calculate odds ratio p-values for each column (SNP) between two matrices.

    Args:
        matrix_a: Case genotype matrix (n_cases x n_snps)
        matrix_b: Control genotype matrix (n_controls x n_snps)

    Returns:
        Array of p-values, one per SNP
    """
    if matrix_a is None or matrix_b is None:
        raise ValueError("Input matrices cannot be None")
    if matrix_a.ndim != 2 or matrix_b.ndim != 2:
        raise ValueError(f"Matrices must be 2D")
    if matrix_a.shape[1] != matrix_b.shape[1]:
        raise ValueError(f"Matrices must have same number of columns")

    p_values = []
    for j in range(matrix_a.shape[1]):
        dtr_case = list(count_genotypes(matrix_a[:, j]))
        dtr_ctrl = list(count_genotypes(matrix_b[:, j]))

        # Add pseudocount for numerical stability
        dtr_case = [x + 0.5 for x in dtr_case]
        dtr_ctrl = [x + 0.5 for x in dtr_ctrl]

        try:
            # Odds ratio: (ctrl_0 * (case_1 + case_2)) / (case_0 * (ctrl_1 + ctrl_2))
            odd_ratio = (dtr_ctrl[0] * (dtr_case[1] + dtr_case[2])) / \
                       (dtr_case[0] * (dtr_ctrl[1] + dtr_ctrl[2]))

            se_ln_or = math.sqrt(
                1 / (dtr_case[1] + dtr_case[2]) +
                1 / dtr_case[0] +
                1 / (dtr_ctrl[1] + dtr_ctrl[2]) +
                1 / dtr_ctrl[0]
            )

            z_value = math.log(odd_ratio) / se_ln_or
            p_value = norm.sf(abs(z_value)) * 2

            if np.isnan(p_value) or np.isinf(p_value):
                p_value = 1.0

        except (ZeroDivisionError, ValueError):
            p_value = 1.0

        p_values.append(p_value)

    return np.array(p_values)


def get_significant_snps(p_values: np.ndarray,
                         top_metric: str = 'threshold',
                         top_metric_value: float = 0.05) -> Dict[int, float]:
    """
    Get significant SNPs based on p-values.

    Args:
        p_values: Array of p-values
        top_metric: 'ratio' for top percentage, 'threshold' for p-value cutoff
        top_metric_value: Threshold value or ratio

    Returns:
        Dict mapping SNP index to p-value for significant SNPs
    """
    if top_metric == 'ratio':
        num_top_snps = int(len(p_values) * top_metric_value)
        indices = np.argsort(p_values)[:num_top_snps]
    elif top_metric == 'threshold':
        indices = np.where(p_values < top_metric_value)[0]
    else:
        raise ValueError("Invalid top_metric. Use 'ratio' or 'threshold'.")

    return {int(i): p_values[i] for i in indices}


def compute_chi2_stat(case_row: List[int],
                      control_row: List[int],
                      pseudocount: float = 0.5) -> Tuple[float, float]:
    """
    Compute chi-square statistic for a 2x3 contingency table.

    Args:
        case_row: [count_0, count_1, count_2] for cases
        control_row: [count_0, count_1, count_2] for controls
        pseudocount: Value to add for numerical stability

    Returns:
        (chi2_statistic, p_value)
    """
    table = np.array([case_row, control_row])
    zero_columns = np.where((table[0] == 0) & (table[1] == 0))[0]
    if len(zero_columns) > 0:
        table = table + pseudocount

    chi2, p_value, _, _ = chi2_contingency(table, correction=False)
    return chi2, p_value
