"""
Generate REGenOV-style figures for GWAS Validation Pipeline results.
Matches the style of Figures 3, 4, 5 from the REGenOV paper.

CORRECT METHODOLOGY:
- REGenOV detects errors in REPORTED STATISTICS (chi-square, MAF)
- Error types are applied to reported chi-square values, NOT raw data
- Detection: if reconstructed MAF differs from reported MAF -> FLAGGED

Paper-Claimed Metrics:
- Detection Accuracy = correctly flagged SNPs / total erroneous SNPs
- delta-MAF = |MAF_reconstructed - MAF_reported|

Reference Figure Styles:
- Figure 3: Detection Accuracy vs Error Level (Chi-square test)
- Figure 4: Detection Accuracy vs Error Level (Odds Ratio)
- Figure 5: Impact of Precision on Detection Accuracy

Usage:
    python generate_regenov_figures.py
    python generate_regenov_figures.py --output figures_regenov
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from enum import Enum
from collections import Counter
import math
from scipy.stats import chi2_contingency
from tqdm import tqdm
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Publication-ready settings
plt.rcParams.update({
    'figure.dpi': 300,
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'font.family': 'serif',
})
sns.set_style("whitegrid")

# Color scheme matching paper style
DATASET_COLORS = {
    'Lactose Intolerance': '#1f77b4',  # Blue
    'Hair Color': '#ff7f0e',            # Orange
    'Eye Color': '#2ca02c',             # Green
}

DIGIT_COLORS = {
    1: '#d62728',  # Red
    2: '#9467bd',  # Purple
    3: '#8c564b',  # Brown
    4: '#e377c2',  # Pink
    5: '#7f7f7f',  # Gray
    6: '#17becf',  # Cyan
}

# Line markers for different conditions
MARKERS = ['o', 's', '^', 'D', 'v', 'p']


# ============= TIMING AND METRICS TRACKING =============

@dataclass
class TimingResults:
    """Track timing for all experiments."""
    per_snp_times: List[float] = field(default_factory=list)
    per_dataset_times: Dict[str, float] = field(default_factory=dict)
    per_method_times: Dict[str, float] = field(default_factory=dict)
    total_snps_validated: int = 0

    def add_snp_time(self, elapsed: float):
        self.per_snp_times.append(elapsed)
        self.total_snps_validated += 1

    def get_summary(self) -> dict:
        return {
            'total_snps_validated': self.total_snps_validated,
            'avg_snp_time_sec': np.mean(self.per_snp_times) if self.per_snp_times else 0,
            'total_snp_time_sec': sum(self.per_snp_times),
            'min_snp_time_sec': min(self.per_snp_times) if self.per_snp_times else 0,
            'max_snp_time_sec': max(self.per_snp_times) if self.per_snp_times else 0,
            'per_dataset_times': self.per_dataset_times,
            'per_method_times': self.per_method_times
        }


@dataclass
class MetricsTracker:
    """Track paper-claimed metrics: Detection Accuracy, delta-MAF."""
    delta_mafs: List[float] = field(default_factory=list)
    true_positives: int = 0   # Correctly flagged (error injected + detected)
    false_negatives: int = 0  # Missed errors (error injected + not detected)
    true_negatives: int = 0   # Correctly passed (no error + not flagged)
    false_positives: int = 0  # Incorrectly flagged (no error + flagged)

    def record_detection(self, delta_maf: Optional[float], error_injected: bool, is_flagged: bool):
        if delta_maf is not None:
            self.delta_mafs.append(delta_maf)

        if error_injected:
            if is_flagged:
                self.true_positives += 1
            else:
                self.false_negatives += 1
        else:
            if is_flagged:
                self.false_positives += 1
            else:
                self.true_negatives += 1

    def get_summary(self) -> dict:
        total_errors = self.true_positives + self.false_negatives
        detection_accuracy = self.true_positives / total_errors if total_errors > 0 else 0

        return {
            'detection_accuracy': detection_accuracy,
            'true_positives': self.true_positives,
            'false_negatives': self.false_negatives,
            'true_negatives': self.true_negatives,
            'false_positives': self.false_positives,
            'avg_delta_maf': np.mean(self.delta_mafs) if self.delta_mafs else 0,
            'max_delta_maf': max(self.delta_mafs) if self.delta_mafs else 0,
            'delta_maf_std': np.std(self.delta_mafs) if self.delta_mafs else 0
        }


# Global trackers
timing_results = TimingResults()
metrics_tracker = MetricsTracker()


class DATASET(Enum):
    lactose = 'lactose'
    hair = 'hair'
    eye = 'eye'


# ============= CORE HELPER FUNCTIONS =============

def get_maf_from_row(case_row):
    """Compute Minor Allele Frequency (MAF) from genotype counts [n0, n1, n2]."""
    total_alleles = sum(case_row) * 2
    if total_alleles == 0:
        return 0.0
    # MAF = (2*n2 + n1) / (2*total)
    maf = (case_row[2] * 2 + case_row[1]) / total_alleles
    return maf


def compute_chi2_stat(case_row, control_row, pseudocount=0.5):
    """Compute chi-square statistic for a 2x3 contingency table."""
    table = np.array([case_row, control_row])
    # Handle zero columns
    zero_columns = np.where((table[0] == 0) & (table[1] == 0))[0]
    if len(zero_columns) > 0:
        table = table + pseudocount
    chi2, p_value, _, _ = chi2_contingency(table, correction=False)
    return chi2, p_value


def compute_odds_ratio(case_row, control_row, pseudocount=0.5):
    """Compute odds ratio for a 2x3 contingency table (collapsed to 2x2)."""
    # Collapse to 2x2: (0) vs (1+2) genotypes
    case_0 = case_row[0] + pseudocount
    case_12 = case_row[1] + case_row[2] + pseudocount
    ctrl_0 = control_row[0] + pseudocount
    ctrl_12 = control_row[1] + control_row[2] + pseudocount

    odds_ratio = (case_12 * ctrl_0) / (case_0 * ctrl_12 + 1e-10)
    return odds_ratio


def get_genotype_counts(snp_column):
    """Get genotype counts [count_0, count_1, count_2] from raw SNP column."""
    counts = Counter(snp_column)
    return [counts.get(0, 0), counts.get(1, 0), counts.get(2, 0)]


def round_float(value, decimal_digits):
    """Round a float to specified decimal digits."""
    return round(value, decimal_digits)


# ============= REGenOV GRID SEARCH FUNCTIONS =============
# These reconstruct case rows from reported chi-square values

exact_matches = []  # Global list to store matches during grid search


def calc_chi2_for_case(case_row, control_row, pseudocount=0.5):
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


def calc_odds_for_case(case_row, control_row, pseudocount=0.5):
    """Compute odds ratio for given case row and control row."""
    case_0 = case_row[0] + pseudocount
    case_12 = case_row[1] + case_row[2] + pseudocount
    ctrl_0 = control_row[0] + pseudocount
    ctrl_12 = control_row[1] + control_row[2] + pseudocount
    return (case_12 * ctrl_0) / (case_0 * ctrl_12 + 1e-10)


def grid_search_rectangle(x1, y1, x2, y2, n_case, control_row, target_value,
                          gwas_method, tol=1e-6, find_all=False, pseudocount=0.5):
    """
    Grid search within a rectangle to find case rows matching target statistic.

    Args:
        x1, y1: Lower bounds for case_0, case_1
        x2, y2: Upper bounds for case_0, case_1
        n_case: Total number of cases (case_0 + case_1 + case_2 = n_case)
        control_row: Control genotype counts [ctrl_0, ctrl_1, ctrl_2]
        target_value: Target chi-square or odds ratio
        gwas_method: Function to compute statistic (calc_chi2_for_case or calc_odds_for_case)
        tol: Tolerance for matching
        find_all: If True, find all matches; if False, stop at first match
    """
    global exact_matches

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


def recursive_search(x1, y1, x2, y2, n_case, control_row, target_value,
                     gwas_method, tol=1e-6, find_all=False, pseudocount=0.5, t=5):
    """
    Recursively divide and search rectangles for matching case rows.

    Note: Chi-square values are NOT monotonic across the case row space, so we
    cannot prune based on corner values alone. We do simple recursive subdivision
    until reaching small enough regions to grid search.
    """
    global exact_matches

    if (not find_all) and exact_matches:
        return

    # Base case: rectangle is small enough to search directly
    if (x2 - x1) <= t and (y2 - y1) <= t:
        grid_search_rectangle(x1, y1, x2, y2, n_case, control_row, target_value,
                             gwas_method, tol, find_all, pseudocount)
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
                           gwas_method, tol, find_all, pseudocount, t)


def mc_find_outer_points(n_samples, x_range, y_range, n_case, control_row,
                          target_value, d, gwas_method, pseudocount=0.5):
    """
    Monte Carlo sampling to find points near the target value.
    Returns points that can be used to define a bounding box for grid search.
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


def find_target_region_and_search(n_mc_samples, n_case, control_row, target_value,
                                   gwas_method_type='chi2', d=5, t=5, tol=1e-6,
                                   pseudocount=0.5, find_all=False, debug=False):
    """
    Main REGenOV function: find case rows that produce the target statistic.

    Args:
        n_mc_samples: Number of Monte Carlo samples to find bounding region
        n_case: Total number of cases
        control_row: Control genotype counts [ctrl_0, ctrl_1, ctrl_2]
        target_value: Target chi-square or odds ratio (rounded)
        gwas_method_type: 'chi2' or 'odds'
        d: Distance threshold for Monte Carlo sampling
        t: Threshold for grid search (stop recursion when rect <= t)
        tol: Tolerance for matching target value
        find_all: If True, find all matching case rows

    Returns:
        None (results stored in global exact_matches)
    """
    global exact_matches
    exact_matches.clear()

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
                        gwas_method, tol, find_all, pseudocount, t)
        return

    # Step 2: Compute bounding box from outer points with larger margin
    xs = [p[0] for p in outer_points]
    ys = [p[1] for p in outer_points]
    margin = max(10, (max(xs) - min(xs)) // 2, (max(ys) - min(ys)) // 2)
    min_x, max_x = max(0, min(xs) - margin), min(n_case, max(xs) + margin)
    min_y, max_y = max(0, min(ys) - margin), min(n_case, max(ys) + margin)

    # Step 3: Recursive search within bounding box
    recursive_search(min_x, min_y, max_x, max_y, n_case, control_row, target_value,
                    gwas_method, tol, find_all, pseudocount, t)


def get_best_guess(guesses, target_maf):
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


# ============= DATA LOADING =============

def load_data(dataset):
    """Load original target (cases) and reference (controls) data."""
    target = pd.read_csv(f'data/cleansed/{dataset.name}/data.csv', index_col=0).values
    reference = pd.read_csv(f'data/cleansed/{dataset.name}/reference.csv', index_col=0).values
    return target, reference


def get_significant_snps(target, reference, alpha=0.05, max_snps=100):
    """
    Get significant SNPs for testing.

    Returns:
        list of dicts with keys: snp_id, case_row, control_row, true_chi2, true_maf
    """
    n_snps = target.shape[1]
    n_cases = target.shape[0]
    significant_snps = []

    for snp_idx in range(n_snps):
        case_row = get_genotype_counts(target[:, snp_idx])
        control_row = get_genotype_counts(reference[:, snp_idx])

        chi2, p_value = compute_chi2_stat(case_row, control_row)

        if p_value < alpha:
            maf = get_maf_from_row(case_row)
            significant_snps.append({
                'snp_id': snp_idx,
                'case_row': case_row,
                'control_row': control_row,
                'true_chi2': chi2,
                'true_maf': maf,
                'n_cases': n_cases
            })

        if len(significant_snps) >= max_snps:
            break

    return significant_snps


# ============= CORE VALIDATION FUNCTION =============

def validate_single_snp_regenov(reported_chi2, true_maf, control_row, n_cases,
                                 gwas_method_type='chi2', decimal_digits=6,
                                 maf_threshold=0.05, track_timing=True):
    """
    Run REGenOV validation on a single SNP.

    This is the core REGenOV algorithm:
    1. Reconstruct case row from reported chi-square using grid search
    2. Compute MAF from reconstructed case row
    3. Compare reconstructed MAF vs true (reported) MAF
    4. If delta-MAF > threshold -> Error detected (FLAGGED)

    Paper Metrics:
    - Detection Accuracy = correctly flagged SNPs / total erroneous SNPs
    - delta-MAF = |MAF_reconstructed - MAF_reported|

    Args:
        reported_chi2: The reported chi-square statistic (possibly corrupted)
        true_maf: The true (reported) MAF value
        control_row: Control genotype counts [ctrl_0, ctrl_1, ctrl_2]
        n_cases: Number of cases
        gwas_method_type: 'chi2' or 'odds'
        decimal_digits: Precision for chi2 matching
        maf_threshold: Maximum acceptable delta-MAF
        track_timing: Whether to track timing for this SNP

    Returns:
        (is_flagged: bool, delta_maf: float, reconstructed_maf: float or None, elapsed_time: float)
    """
    global exact_matches, timing_results

    start_time = time.time()

    # Use slightly larger tolerance to account for floating point precision
    # The tolerance should allow for rounding at the specified decimal places
    tol = 10 ** -(decimal_digits - 1) * 0.5  # Half of the precision step
    target_value = round_float(reported_chi2, decimal_digits)

    # Run REGenOV grid search
    find_target_region_and_search(
        n_mc_samples=max(1000, n_cases * 10),
        n_case=n_cases,
        control_row=control_row,
        target_value=target_value,
        gwas_method_type=gwas_method_type,
        d=max(5, reported_chi2 * 0.1),
        t=5,
        tol=tol,
        find_all=True,
        debug=False
    )

    if not exact_matches:
        # No matching case row found - this indicates an error
        elapsed_time = time.time() - start_time
        if track_timing:
            timing_results.add_snp_time(elapsed_time)
        return True, None, None, elapsed_time

    # Get best matching case row (by MAF)
    delta_maf, best_guess = get_best_guess(exact_matches, true_maf)
    reconstructed_maf = get_maf_from_row(best_guess) if best_guess else None

    # Detection: delta-MAF > threshold means error detected
    is_flagged = delta_maf > maf_threshold

    elapsed_time = time.time() - start_time

    if track_timing:
        timing_results.add_snp_time(elapsed_time)

    return is_flagged, delta_maf, reconstructed_maf, elapsed_time


# ============= EXPERIMENT FUNCTIONS =============

def run_detection_experiment(dataset, beta_values, error_type='reporting',
                             gwas_method_type='chi2', n_trials=5,
                             decimal_digits=6, maf_threshold=0.05,
                             max_snps=50, seed=42, track_metrics=False):
    """
    Test REGenOV's ability to detect errors in reported statistics.

    This implements the correct methodology:
    1. Load original data (target + reference)
    2. Compute TRUE chi-square and MAF for significant SNPs
    3. For each beta value:
       - Inject error into REPORTED chi-square (not raw data!)
       - Run REGenOV validation
       - Count how many errors were detected
    4. Return detection rates per beta

    Paper Metrics:
    - Detection Accuracy = correctly flagged SNPs / total erroneous SNPs
    - delta-MAF = |MAF_reconstructed - MAF_reported|

    Error Types:
    - Reporting Error (β_r): χ²_reported = χ²_true × Uniform(1-β_r, 1+β_r)
    - Deviation Error (β_d): χ²_reported = χ²_true + N(0, β_d)

    Args:
        dataset: DATASET enum value
        beta_values: List of beta values to test
        error_type: 'reporting' or 'deviation'
        gwas_method_type: 'chi2' or 'odds'
        n_trials: Number of trials per beta value
        decimal_digits: Precision for REGenOV
        maf_threshold: delta-MAF threshold for detection
        max_snps: Maximum number of SNPs to test
        seed: Random seed
        track_metrics: Whether to track detailed metrics

    Returns:
        dict: {beta: detection_rate}
    """
    global metrics_tracker

    dataset_start = time.time()

    print(f"  Loading {dataset.name} data...")
    target, reference = load_data(dataset)

    print(f"  Finding significant SNPs...")
    significant_snps = get_significant_snps(target, reference, max_snps=max_snps)
    n_snps = len(significant_snps)
    print(f"  Found {n_snps} significant SNPs")

    if n_snps == 0:
        print(f"  Warning: No significant SNPs found for {dataset.name}")
        return {beta: 0.0 for beta in beta_values}

    results = {}

    for beta in beta_values:
        print(f"  Testing beta = {beta:.0e}...")
        trial_rates = []

        for trial in range(n_trials):
            np.random.seed(seed + trial)
            detected = 0
            total_errors = 0

            for snp_info in significant_snps:
                true_chi2 = snp_info['true_chi2']
                true_maf = snp_info['true_maf']
                control_row = snp_info['control_row']
                n_cases = snp_info['n_cases']

                # Inject error into REPORTED statistic (not raw data!)
                if error_type == 'reporting':
                    # Reporting error: χ²_reported = χ²_true × Uniform(1-β, 1+β)
                    multiplier = np.random.uniform(1 - beta, 1 + beta)
                    reported_chi2 = true_chi2 * multiplier
                else:
                    # Deviation error: χ²_reported = χ²_true + N(0, β)
                    reported_chi2 = max(0.001, true_chi2 + np.random.normal(0, beta))

                total_errors += 1

                # Run REGenOV validation with timing
                is_flagged, delta_maf, _, elapsed = validate_single_snp_regenov(
                    reported_chi2=reported_chi2,
                    true_maf=true_maf,
                    control_row=control_row,
                    n_cases=n_cases,
                    gwas_method_type=gwas_method_type,
                    decimal_digits=decimal_digits,
                    maf_threshold=maf_threshold
                )

                # Track metrics
                if track_metrics:
                    metrics_tracker.record_detection(
                        delta_maf=delta_maf,
                        error_injected=True,  # All SNPs have error injected
                        is_flagged=is_flagged
                    )

                if is_flagged:
                    detected += 1

            if total_errors > 0:
                detection_rate = detected / total_errors
                trial_rates.append(detection_rate)

        results[beta] = np.mean(trial_rates) if trial_rates else 0.0
        print(f"    Detection accuracy: {results[beta]:.3f}")

    dataset_elapsed = time.time() - dataset_start
    timing_results.per_dataset_times[f"{dataset.name}_{error_type}_{gwas_method_type}"] = dataset_elapsed

    return results


def run_precision_experiment(dataset, digits_values, beta_values,
                              error_type='reporting', gwas_method_type='chi2',
                              n_trials=3, max_snps=30, seed=42):
    """
    Test impact of decimal precision on detection accuracy.

    Args:
        dataset: DATASET enum value
        digits_values: List of precision levels (1-6 decimal digits)
        beta_values: Beta values to test
        error_type: 'reporting' or 'deviation'
        n_trials: Number of trials per condition
        max_snps: Maximum SNPs to test
        seed: Random seed

    Returns:
        dict: {digits: {error_type: {beta: detection_rate}}}
    """
    print(f"  Loading {dataset.name} data...")
    target, reference = load_data(dataset)

    print(f"  Finding significant SNPs...")
    significant_snps = get_significant_snps(target, reference, max_snps=max_snps)
    n_snps = len(significant_snps)
    print(f"  Found {n_snps} significant SNPs")

    results = {}

    for digits in digits_values:
        print(f"  Testing precision = {digits} digits...")
        # MAF threshold scales with precision
        maf_threshold = 10 ** -(digits - 1)  # More precision = stricter threshold
        maf_threshold = max(0.001, min(0.1, maf_threshold))

        results[digits] = {error_type: {}}

        for beta in beta_values:
            trial_rates = []

            for trial in range(n_trials):
                np.random.seed(seed + trial + digits * 100)
                detected = 0
                total_errors = 0

                for snp_info in significant_snps:
                    true_chi2 = snp_info['true_chi2']
                    true_maf = snp_info['true_maf']
                    control_row = snp_info['control_row']
                    n_cases = snp_info['n_cases']

                    # Inject error
                    if error_type == 'reporting':
                        multiplier = np.random.uniform(1 - beta, 1 + beta)
                        reported_chi2 = true_chi2 * multiplier
                    else:
                        reported_chi2 = max(0.001, true_chi2 + np.random.normal(0, beta))

                    total_errors += 1

                    # Run REGenOV with specific precision
                    is_flagged, _, _, _ = validate_single_snp_regenov(
                        reported_chi2=reported_chi2,
                        true_maf=true_maf,
                        control_row=control_row,
                        n_cases=n_cases,
                        gwas_method_type=gwas_method_type,
                        decimal_digits=digits,
                        maf_threshold=maf_threshold
                    )

                    if is_flagged:
                        detected += 1

                if total_errors > 0:
                    trial_rates.append(detected / total_errors)

            results[digits][error_type][beta] = np.mean(trial_rates) if trial_rates else 0.0

    return results


# ============= FIGURE GENERATION =============

def generate_figure_3(results_by_dataset, output_dir='figures_regenov'):
    """
    Generate Figure 3: Detection Accuracy vs Error Level (Chi-square test).
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # (a) Vs. Reporting Error
    ax = axes[0]
    for i, (dataset, results) in enumerate(results_by_dataset.items()):
        if 'reporting' not in results:
            continue
        betas = sorted(results['reporting'].keys())
        rates = [results['reporting'][b] for b in betas]
        ax.plot(betas, rates, marker=MARKERS[i % len(MARKERS)], label=dataset,
                color=DATASET_COLORS.get(dataset, f'C{i}'), linewidth=2, markersize=6)

    ax.set_xscale('log')
    ax.set_xlabel(r'$\beta_r$ (logscale)')
    ax.set_ylabel('Detection Accuracy')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(title='Dataset', loc='lower right')
    ax.set_title('(a) Vs. Reporting Error')
    ax.grid(True, alpha=0.3)

    # (b) Vs. Deviation Error
    ax = axes[1]
    for i, (dataset, results) in enumerate(results_by_dataset.items()):
        if 'deviation' not in results:
            continue
        betas = sorted(results['deviation'].keys())
        rates = [results['deviation'][b] for b in betas]
        ax.plot(betas, rates, marker=MARKERS[i % len(MARKERS)], label=dataset,
                color=DATASET_COLORS.get(dataset, f'C{i}'), linewidth=2, markersize=6)

    ax.set_xscale('log')
    ax.set_xlabel(r'$\beta_d$ (logscale)')
    ax.set_ylabel('Detection Accuracy')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(title='Dataset', loc='lower right')
    ax.set_title('(b) Vs. Deviation Error')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(output_dir).mkdir(exist_ok=True)
    plt.savefig(f'{output_dir}/fig3_detection_accuracy_chi2.png', bbox_inches='tight', dpi=300)
    plt.savefig(f'{output_dir}/fig3_detection_accuracy_chi2.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 3 to {output_dir}/")


def generate_figure_4(results_by_dataset, output_dir='figures_regenov'):
    """
    Generate Figure 4: Detection Accuracy vs Error Level (Odds Ratio test).
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # (a) Vs. Reporting Error
    ax = axes[0]
    for i, (dataset, results) in enumerate(results_by_dataset.items()):
        if 'reporting' not in results:
            continue
        betas = sorted(results['reporting'].keys())
        rates = [results['reporting'][b] for b in betas]
        ax.plot(betas, rates, marker=MARKERS[i % len(MARKERS)], label=dataset,
                color=DATASET_COLORS.get(dataset, f'C{i}'), linewidth=2, markersize=6)

    ax.set_xscale('log')
    ax.set_xlabel(r'$\beta_r$ (logscale)')
    ax.set_ylabel('Detection Accuracy')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(title='Dataset', loc='lower right')
    ax.set_title('(a) Vs. Reporting Error')
    ax.grid(True, alpha=0.3)

    # (b) Vs. Deviation Error
    ax = axes[1]
    for i, (dataset, results) in enumerate(results_by_dataset.items()):
        if 'deviation' not in results:
            continue
        betas = sorted(results['deviation'].keys())
        rates = [results['deviation'][b] for b in betas]
        ax.plot(betas, rates, marker=MARKERS[i % len(MARKERS)], label=dataset,
                color=DATASET_COLORS.get(dataset, f'C{i}'), linewidth=2, markersize=6)

    ax.set_xscale('log')
    ax.set_xlabel(r'$\beta_d$ (logscale)')
    ax.set_ylabel('Detection Accuracy')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(title='Dataset', loc='lower right')
    ax.set_title('(b) Vs. Deviation Error')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(output_dir).mkdir(exist_ok=True)
    plt.savefig(f'{output_dir}/fig4_detection_accuracy_odds.png', bbox_inches='tight', dpi=300)
    plt.savefig(f'{output_dir}/fig4_detection_accuracy_odds.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 4 to {output_dir}/")


def generate_figure_5(results_by_digits, output_dir='figures_regenov'):
    """
    Generate Figure 5: Impact of Precision on Detection Accuracy.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # (a) Vs. Reporting Error
    ax = axes[0]
    for digits in sorted(results_by_digits.keys()):
        results = results_by_digits[digits]
        if 'reporting' in results:
            betas = sorted(results['reporting'].keys())
            rates = [results['reporting'][b] for b in betas]
            ax.plot(betas, rates, marker=MARKERS[digits % len(MARKERS)],
                    label=str(digits), color=DIGIT_COLORS.get(digits, f'C{digits}'),
                    linewidth=2, markersize=6)

    ax.set_xscale('log')
    ax.set_xlabel(r'$\beta_r$ (log scale)')
    ax.set_ylabel('Detection Accuracy')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(title='Digits', loc='lower right')
    ax.set_title('(a) Vs. Reporting Error')
    ax.grid(True, alpha=0.3)

    # (b) Vs. Deviation Error
    ax = axes[1]
    for digits in sorted(results_by_digits.keys()):
        results = results_by_digits[digits]
        if 'deviation' in results:
            betas = sorted(results['deviation'].keys())
            rates = [results['deviation'][b] for b in betas]
            ax.plot(betas, rates, marker=MARKERS[digits % len(MARKERS)],
                    label=str(digits), color=DIGIT_COLORS.get(digits, f'C{digits}'),
                    linewidth=2, markersize=6)

    ax.set_xscale('log')
    ax.set_xlabel(r'$\beta_d$ (log scale)')
    ax.set_ylabel('Detection Accuracy')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(title='Digits', loc='lower right')
    ax.set_title('(b) Vs. Deviation Error')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(output_dir).mkdir(exist_ok=True)
    plt.savefig(f'{output_dir}/fig5_precision_impact.png', bbox_inches='tight', dpi=300)
    plt.savefig(f'{output_dir}/fig5_precision_impact.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 5 to {output_dir}/")


def save_timing_results(output_dir='figures_timing'):
    """Save timing results to JSON file."""
    global timing_results, metrics_tracker

    Path(output_dir).mkdir(exist_ok=True)

    results = {
        'method': 'REGenOV',
        'timing': timing_results.get_summary(),
        'metrics': metrics_tracker.get_summary()
    }

    output_path = f'{output_dir}/regenov_timing_results.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nTiming results saved to {output_path}")
    return results


def run_experiments_and_generate_figures(output_dir='figures_regenov'):
    """
    Run validation experiments and generate all figures using REAL DATA.

    Paper Metrics Tracked:
    - Detection Accuracy = correctly flagged SNPs / total erroneous SNPs
    - delta-MAF = |MAF_reconstructed - MAF_reported|
    """
    global timing_results, metrics_tracker

    # Reset global trackers
    timing_results = TimingResults()
    metrics_tracker = MetricsTracker()

    method_start = time.time()

    print("=" * 60)
    print("Generating REGenOV-style Figures")
    print("Using REAL DATA (lactose, hair, eye datasets)")
    print("=" * 60)
    print("\nMethodology:")
    print("  - Error injection: Applied to REPORTED statistics (not raw data)")
    print("  - Validation: REGenOV grid search + MAF comparison")
    print("  - Detection: delta-MAF > threshold -> Error flagged")
    print("\nPaper Metrics:")
    print("  - Detection Accuracy = correctly flagged / total erroneous")
    print("  - delta-MAF = |MAF_reconstructed - MAF_reported|")
    print("=" * 60)

    # Beta values (10^-6 to 10^-1)
    beta_values = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

    # ===== Figure 3: Detection Accuracy (Chi-square) =====
    print("\n--- Generating Figure 3 Data (Chi-square) ---")
    results_by_dataset_chi2 = {}

    for dataset in [DATASET.lactose, DATASET.hair, DATASET.eye]:
        dataset_name = {
            'lactose': 'Lactose Intolerance',
            'hair': 'Hair Color',
            'eye': 'Eye Color'
        }.get(dataset.name, dataset.name)

        print(f"\nProcessing {dataset_name}...")

        try:
            # Reporting error
            print("  Running reporting error experiment...")
            reporting_results = run_detection_experiment(
                dataset, beta_values, error_type='reporting',
                gwas_method_type='chi2', n_trials=3, max_snps=50,
                track_metrics=True
            )

            # Deviation error
            print("  Running deviation error experiment...")
            deviation_results = run_detection_experiment(
                dataset, beta_values, error_type='deviation',
                gwas_method_type='chi2', n_trials=3, max_snps=50,
                track_metrics=True
            )

            results_by_dataset_chi2[dataset_name] = {
                'reporting': reporting_results,
                'deviation': deviation_results
            }

            print(f"  {dataset_name} complete!")

        except FileNotFoundError as e:
            print(f"  Skipping {dataset_name}: {e}")
            continue

    if results_by_dataset_chi2:
        generate_figure_3(results_by_dataset_chi2, output_dir)

    # ===== Figure 4: Detection Accuracy (Odds Ratio) =====
    print("\n--- Generating Figure 4 Data (Odds Ratio) ---")
    results_by_dataset_odds = {}

    for dataset in [DATASET.lactose, DATASET.hair, DATASET.eye]:
        dataset_name = {
            'lactose': 'Lactose Intolerance',
            'hair': 'Hair Color',
            'eye': 'Eye Color'
        }.get(dataset.name, dataset.name)

        print(f"\nProcessing {dataset_name}...")

        try:
            # Reporting error
            print("  Running reporting error experiment (odds ratio)...")
            reporting_results = run_detection_experiment(
                dataset, beta_values, error_type='reporting',
                gwas_method_type='odds', n_trials=3, max_snps=50,
                track_metrics=True
            )

            # Deviation error
            print("  Running deviation error experiment (odds ratio)...")
            deviation_results = run_detection_experiment(
                dataset, beta_values, error_type='deviation',
                gwas_method_type='odds', n_trials=3, max_snps=50,
                track_metrics=True
            )

            results_by_dataset_odds[dataset_name] = {
                'reporting': reporting_results,
                'deviation': deviation_results
            }

            print(f"  {dataset_name} complete!")

        except FileNotFoundError as e:
            print(f"  Skipping {dataset_name}: {e}")
            continue

    if results_by_dataset_odds:
        generate_figure_4(results_by_dataset_odds, output_dir)

    # ===== Figure 5: Impact of Precision =====
    print("\n--- Generating Figure 5 Data (Precision Impact) ---")
    digits_values = [1, 2, 3, 4, 5, 6]

    try:
        # Use lactose dataset (representative)
        print("\nRunning precision experiments on Lactose dataset...")

        # Reporting error
        print("  Running reporting error precision experiment...")
        results_reporting = run_precision_experiment(
            DATASET.lactose, digits_values, beta_values,
            error_type='reporting', n_trials=2, max_snps=30
        )

        # Deviation error
        print("  Running deviation error precision experiment...")
        results_deviation = run_precision_experiment(
            DATASET.lactose, digits_values, beta_values,
            error_type='deviation', n_trials=2, max_snps=30
        )

        # Combine results
        results_by_digits = {}
        for digits in digits_values:
            results_by_digits[digits] = {
                'reporting': results_reporting[digits]['reporting'],
                'deviation': results_deviation[digits]['deviation']
            }

        generate_figure_5(results_by_digits, output_dir)

    except FileNotFoundError as e:
        print(f"  Skipping Figure 5: {e}")

    # Record total method time
    total_elapsed = time.time() - method_start
    timing_results.per_method_times['REGenOV_total'] = total_elapsed

    # Save timing and metrics results
    timing_data = save_timing_results('figures_timing')

    print("\n" + "=" * 60)
    print("REGenOV figure generation complete!")
    print(f"Figures saved to: {output_dir}/")
    print("\n--- Timing Summary ---")
    print(f"Total SNPs validated: {timing_data['timing']['total_snps_validated']}")
    print(f"Avg per-SNP time: {timing_data['timing']['avg_snp_time_sec']:.3f} sec")
    print(f"Min per-SNP time: {timing_data['timing']['min_snp_time_sec']:.3f} sec")
    print(f"Max per-SNP time: {timing_data['timing']['max_snp_time_sec']:.3f} sec")
    print(f"Total REGenOV time: {total_elapsed:.1f} sec")
    print("\n--- Paper Metrics Summary ---")
    metrics = timing_data['metrics']
    print(f"Detection Accuracy: {metrics['detection_accuracy']:.3f}")
    print(f"True Positives: {metrics['true_positives']}")
    print(f"False Negatives: {metrics['false_negatives']}")
    print(f"Avg delta-MAF: {metrics['avg_delta_maf']:.4f}")
    print(f"Max delta-MAF: {metrics['max_delta_maf']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Generate REGenOV-style figures')
    parser.add_argument('--output', type=str, default='figures_regenov',
                        help='Output directory for figures')
    args = parser.parse_args()

    run_experiments_and_generate_figures(output_dir=args.output)
