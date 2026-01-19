"""
Grid Search Algorithm for REGenOV

Implements the grid search and recursive subdivision algorithms for
finding case genotype counts that produce a target chi-square statistic.
"""

import numpy as np
from scipy.stats import chi2_contingency
from typing import List, Tuple, Callable, Optional


def calc_chi2_for_case(case_row: Tuple[int, int, int],
                       control_row: List[int],
                       pseudocount: float = 0.5) -> float:
    """Compute chi-square for given case row and control row."""
    table = np.array([list(case_row), list(control_row)])
    zero_columns = np.where((table[0] == 0) & (table[1] == 0))[0]
    if len(zero_columns) > 0:
        table = table + pseudocount
    try:
        chi2, _, _, _ = chi2_contingency(table, correction=False)
        return chi2
    except:
        return float('inf')


def calc_odds_for_case(case_row: Tuple[int, int, int],
                       control_row: List[int],
                       pseudocount: float = 0.5) -> float:
    """Compute odds ratio for given case row and control row."""
    case_0 = case_row[0] + pseudocount
    case_12 = case_row[1] + case_row[2] + pseudocount
    ctrl_0 = control_row[0] + pseudocount
    ctrl_12 = control_row[1] + control_row[2] + pseudocount
    return (case_12 * ctrl_0) / (case_0 * ctrl_12 + 1e-10)


def grid_search_rectangle(x1: int, y1: int, x2: int, y2: int,
                          n_case: int,
                          control_row: List[int],
                          target_value: float,
                          gwas_method: Callable,
                          tol: float = 1e-6,
                          find_all: bool = False,
                          pseudocount: float = 0.5,
                          exact_matches: List = None) -> None:
    """
    Grid search within a rectangle to find case rows matching target statistic.

    Args:
        x1, y1: Lower bounds for case_0, case_1
        x2, y2: Upper bounds for case_0, case_1
        n_case: Total number of cases
        control_row: Control genotype counts
        target_value: Target chi-square or odds ratio
        gwas_method: Function to compute statistic
        tol: Tolerance for matching
        find_all: If True, find all matches
        exact_matches: List to store matches (modified in place)
    """
    if exact_matches is None:
        exact_matches = []

    if (not find_all) and exact_matches:
        return

    # Clamp bounds
    x1, x2 = max(0, int(x1)), min(n_case, int(x2))
    y1, y2 = max(0, int(y1)), min(n_case, int(y2))

    for case_0 in range(x1, x2 + 1):
        for case_1 in range(y1, y2 + 1):
            case_2 = n_case - case_0 - case_1
            if case_2 < 0 or case_2 > n_case:
                continue

            case_row = (case_0, case_1, case_2)
            stat_value = gwas_method(case_row, control_row, pseudocount)

            if abs(stat_value - target_value) < tol:
                exact_matches.append((case_row, stat_value))
                if not find_all:
                    return


def recursive_search(x1: int, y1: int, x2: int, y2: int,
                     n_case: int,
                     control_row: List[int],
                     target_value: float,
                     gwas_method: Callable,
                     tol: float = 1e-6,
                     find_all: bool = False,
                     pseudocount: float = 0.5,
                     t: int = 5,
                     exact_matches: List = None) -> None:
    """
    Recursively divide and search rectangles for matching case rows.

    Args:
        x1, y1, x2, y2: Rectangle bounds
        n_case: Total number of cases
        control_row: Control genotype counts
        target_value: Target statistic value
        gwas_method: Function to compute statistic
        tol: Tolerance for matching
        find_all: If True, find all matches
        t: Threshold for grid search
        exact_matches: List to store matches
    """
    if exact_matches is None:
        exact_matches = []

    if (not find_all) and exact_matches:
        return

    # Base case: rectangle is small enough to search directly
    if (x2 - x1) <= t and (y2 - y1) <= t:
        grid_search_rectangle(x1, y1, x2, y2, n_case, control_row, target_value,
                             gwas_method, tol, find_all, pseudocount, exact_matches)
        return

    # Divide into 4 quadrants and recurse
    mid_x = (x1 + x2) // 2
    mid_y = (y1 + y2) // 2

    quadrants = [
        (x1, y1, mid_x, mid_y),
        (mid_x, y1, x2, mid_y),
        (x1, mid_y, mid_x, y2),
        (mid_x, mid_y, x2, y2)
    ]

    for qx1, qy1, qx2, qy2 in quadrants:
        if qx2 >= qx1 and qy2 >= qy1:
            recursive_search(qx1, qy1, qx2, qy2, n_case, control_row, target_value,
                           gwas_method, tol, find_all, pseudocount, t, exact_matches)


def mc_find_outer_points(n_samples: int,
                         x_range: Tuple[int, int],
                         y_range: Tuple[int, int],
                         n_case: int,
                         control_row: List[int],
                         target_value: float,
                         d: float,
                         gwas_method: Callable,
                         pseudocount: float = 0.5) -> List[Tuple[int, int]]:
    """
    Monte Carlo sampling to find points near the target value.

    Args:
        n_samples: Number of Monte Carlo samples
        x_range, y_range: Sampling ranges for case_0, case_1
        n_case: Total number of cases
        control_row: Control genotype counts
        target_value: Target statistic value
        d: Distance threshold
        gwas_method: Function to compute statistic

    Returns:
        List of (case_0, case_1) points near target
    """
    outer_points = []

    for _ in range(n_samples):
        case_0 = np.random.randint(x_range[0], x_range[1] + 1)
        case_1 = np.random.randint(y_range[0], y_range[1] + 1)
        case_2 = n_case - case_0 - case_1

        if case_2 < 0 or case_2 > n_case:
            continue

        case_row = (case_0, case_1, case_2)
        stat_value = gwas_method(case_row, control_row, pseudocount)

        if abs(stat_value - target_value) <= d:
            outer_points.append((case_0, case_1))

    return outer_points
