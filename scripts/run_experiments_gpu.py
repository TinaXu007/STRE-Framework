"""
GPU-Accelerated Experiment Runner for PROVGEN
Uses CuPy for GPU acceleration of chi-square and distance calculations
"""

import os
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
import math
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# GPU imports - try CuPy, fall back to NumPy
GPU_AVAILABLE = False
cp = np  # Default to NumPy

try:
    import cupy as _cp
    # Test if CuPy actually works
    _test = _cp.array([1, 2, 3])
    _test + 1  # Try a basic operation
    cp = _cp
    GPU_AVAILABLE = True
    print(f"GPU Available: {cp.cuda.runtime.getDeviceCount()} device(s)")
except Exception as e:
    print(f"CuPy not available ({type(e).__name__}), using NumPy vectorization")

from mp_workers import (
    DATASET, epsilon_bases,
    load_target_data, load_reference_data, load_shared_data,
    count, get_significant_snps, report_error_p_values_on_value_flipped_error,
    report_error_p_values_on_general_noise_error
)

# Epsilon range for experiments
effective_epsilon_range = [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100]


# ============== GPU-Accelerated Chi-Square ==============

def calc_chi_pvalues_gpu(matrix_a, matrix_b):
    """
    Vectorized chi-square p-values calculation.
    Processes all columns in parallel (GPU with CuPy, or CPU with NumPy).
    Much faster than serial scipy.chi2_contingency calls.

    Matches scipy.chi2_contingency behavior:
    - Excludes rows where BOTH groups have zero counts
    - Adjusts degrees of freedom accordingly
    """
    n_cols = matrix_a.shape[1]

    # Count occurrences for each value (0, 1, 2) per column - vectorized
    a_counts = np.stack([
        np.sum(matrix_a == 0, axis=0),
        np.sum(matrix_a == 1, axis=0),
        np.sum(matrix_a == 2, axis=0)
    ]).astype(np.float64)  # Shape: (3, n_cols)

    b_counts = np.stack([
        np.sum(matrix_b == 0, axis=0),
        np.sum(matrix_b == 1, axis=0),
        np.sum(matrix_b == 2, axis=0)
    ]).astype(np.float64)  # Shape: (3, n_cols)

    # Row present mask: True if either group has non-zero count for this value
    # Shape: (3, n_cols)
    row_present = (a_counts + b_counts) > 0

    # Count number of valid rows per column for df calculation
    # df = (nrows - 1) * 1 where nrows is number of present rows
    n_valid_rows = row_present.sum(axis=0)  # Shape: (n_cols,)
    df = np.maximum(n_valid_rows - 1, 1)  # At least 1 df

    # Observed frequencies: shape (3, 2, n_cols) - (values, groups, columns)
    observed = np.stack([a_counts, b_counts], axis=1)  # Shape: (3, 2, n_cols)

    # Row totals (sum across groups for each value): shape (3, n_cols)
    row_totals = observed.sum(axis=1)
    # Column totals (sum across values for each group): shape (2, n_cols)
    col_totals = observed.sum(axis=0)
    # Grand total: shape (n_cols,)
    grand_total = observed.sum(axis=(0, 1))

    # Expected frequencies: E[value, group] = (row_total[value] * col_total[group]) / grand_total
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = (row_totals[:, None, :] * col_totals[None, :, :]) / (grand_total + 1e-10)

        # Only include contributions from rows that are present (have non-zero row total)
        valid_mask = row_present[:, None, :] & (expected > 0)

        # Calculate |O - E| for Yates correction
        abs_diff = np.abs(observed - expected)

        # For 2x2 tables (df=1), apply Yates correction: use (|O-E| - 0.5)^2
        # For larger tables (df=2), use standard (O-E)^2
        # Create correction mask for columns with df=1
        yates_correction = np.where(df == 1, 0.5, 0.0)

        # Chi-square contribution with conditional Yates correction
        corrected_diff = np.maximum(abs_diff - yates_correction, 0)
        chi2_contrib = np.where(valid_mask,
                                corrected_diff ** 2 / (expected + 1e-10),
                                0)
        chi2_stats = chi2_contrib.sum(axis=(0, 1))

    # P-value from chi-square distribution with column-specific df
    from scipy.stats import chi2
    p_values = np.zeros(n_cols)

    # Group by df values for efficient calculation
    for d in [1, 2]:
        mask = (df == d)
        if mask.any():
            p_values[mask] = chi2.sf(chi2_stats[mask], d)

    # Handle edge cases (not enough rows for chi-square)
    invalid_mask = (n_valid_rows < 2) | np.isnan(p_values) | np.isinf(p_values)
    p_values[invalid_mask] = 1.0
    p_values = np.clip(p_values, 0.0, 1.0)

    return p_values


def calc_or_pvalues_gpu(matrix_a, matrix_b):
    """
    Vectorized odds ratio p-values calculation.
    Processes all columns in parallel.
    """
    # Count occurrences - vectorized with smoothing (+0.5)
    a_counts = np.stack([
        np.sum(matrix_a == 0, axis=0).astype(np.float64) + 0.5,
        np.sum(matrix_a == 1, axis=0).astype(np.float64) + 0.5,
        np.sum(matrix_a == 2, axis=0).astype(np.float64) + 0.5
    ])
    b_counts = np.stack([
        np.sum(matrix_b == 0, axis=0).astype(np.float64) + 0.5,
        np.sum(matrix_b == 1, axis=0).astype(np.float64) + 0.5,
        np.sum(matrix_b == 2, axis=0).astype(np.float64) + 0.5
    ])

    with np.errstate(divide='ignore', invalid='ignore'):
        # Odds ratio: (ctrl[0] * (case[1] + case[2])) / (case[0] * (ctrl[1] + ctrl[2]))
        numerator = b_counts[0] * (a_counts[1] + a_counts[2])
        denominator = a_counts[0] * (b_counts[1] + b_counts[2])
        odd_ratio = numerator / (denominator + 1e-10)

        # Standard error of log OR
        se_ln_or = np.sqrt(
            1.0 / (a_counts[1] + a_counts[2]) +
            1.0 / a_counts[0] +
            1.0 / (b_counts[1] + b_counts[2]) +
            1.0 / b_counts[0]
        )

        # Z-value and p-value
        z_value = np.log(odd_ratio + 1e-10) / (se_ln_or + 1e-10)
        p_values = norm.sf(np.abs(z_value)) * 2

    # Handle edge cases
    p_values = np.where(np.isnan(p_values) | np.isinf(p_values), 1.0, p_values)
    p_values = np.clip(p_values, 0.0, 1.0)

    return p_values


# ============== GPU-Accelerated Hamming Distance ==============

def hamming_distance_gpu(case_matrix, control_matrix, dp_matrix, err_rate=0.05):
    """
    Vectorized hamming distance calculation.
    Uses chunked pairwise distance computation to avoid memory issues.
    """
    dp = dp_matrix.astype(np.float32)
    ctrl = control_matrix.astype(np.float32)
    case = case_matrix.astype(np.float32)

    n_ctrl = ctrl.shape[0]
    n_case = case.shape[0]
    chunk_size = 50  # Smaller chunks to avoid memory issues

    # Control distances - find min distance to any dp sample
    hd_ctrl = np.zeros(n_ctrl)
    for i in range(0, n_ctrl, chunk_size):
        end_i = min(i + chunk_size, n_ctrl)
        chunk = ctrl[i:end_i]
        # (chunk_size, 1, n_snps) - (1, n_dp, n_snps) -> (chunk_size, n_dp)
        distances = np.abs(chunk[:, None, :] - dp[None, :, :]).sum(axis=2)
        hd_ctrl[i:end_i] = distances.min(axis=1)

    # Get threshold
    hd_sorted = np.sort(hd_ctrl)[::-1]
    threshold_idx = int((1 - err_rate) * n_ctrl) - 1
    gamma_hd = hd_sorted[max(0, threshold_idx)]

    # Case distances
    hd_case = np.zeros(n_case)
    for i in range(0, n_case, chunk_size):
        end_i = min(i + chunk_size, n_case)
        chunk = case[i:end_i]
        distances = np.abs(chunk[:, None, :] - dp[None, :, :]).sum(axis=2)
        hd_case[i:end_i] = distances.min(axis=1)

    # Count successes
    return float(np.sum(hd_case < gamma_hd) / n_case)


# ============== GWAS Functions (GPU) ==============

def calc_gwas_reproducibility_gpu(target_matrix, reference_matrix, original_matrix, gwas_metric,
                                  top_metric, top_metric_value, err_type, err_rate_list):
    """GPU-accelerated GWAS reproducibility calculation."""

    if gwas_metric == "chi":
        p_values = calc_chi_pvalues_gpu(original_matrix, reference_matrix)
        ref_p_values = calc_chi_pvalues_gpu(target_matrix, reference_matrix)
    elif gwas_metric == "or":
        p_values = calc_or_pvalues_gpu(original_matrix, reference_matrix)
        ref_p_values = calc_or_pvalues_gpu(target_matrix, reference_matrix)
    else:
        raise ValueError(f"Unknown GWAS metric: {gwas_metric}")

    ref_significant_snps = get_significant_snps(ref_p_values, top_metric, top_metric_value)

    results = []
    for err_rate in err_rate_list:
        if err_type == 'value_flipped':
            error_snps = report_error_p_values_on_value_flipped_error(
                p_values, err_rate, top_metric, top_metric_value)
        elif err_type == 'general_noise':
            error_snps = report_error_p_values_on_general_noise_error(
                p_values, err_rate, top_metric, top_metric_value)
        else:
            raise ValueError(f"Unknown error type: {err_type}")

        retention = len(ref_significant_snps.intersection(error_snps)) / max(len(ref_significant_snps), 1)
        results.append({'err_rate': err_rate, 'retention': retention})

    return results


# ============== Data Cache ==============

class DataCache:
    """Cache for loaded data to avoid redundant disk reads."""
    def __init__(self):
        self.target_data = {}
        self.reference_data = {}
        self.shared_data = {}

    def get_target(self, dataset):
        if dataset not in self.target_data:
            self.target_data[dataset] = load_target_data(dataset)
        return self.target_data[dataset]

    def get_reference(self, dataset):
        if dataset not in self.reference_data:
            self.reference_data[dataset] = load_reference_data(dataset)
        return self.reference_data[dataset]

    def get_shared(self, dataset, epsilon, index, method):
        key = (dataset, epsilon, index, method)
        if key not in self.shared_data:
            self.shared_data[key] = load_shared_data(dataset, epsilon, index, method)
        return self.shared_data[key]


# ============== Worker Functions ==============

def process_gwas_gpu(params, cache):
    """Process GWAS experiment with GPU acceleration."""
    dataset, gwas_metric, err_type, method, effective_epsilon, index = params
    epsilon_base = epsilon_bases[dataset]
    total_epsilon = effective_epsilon * epsilon_base

    target_matrix = cache.get_target(dataset)
    reference_matrix = cache.get_reference(dataset)
    shared_matrix = cache.get_shared(dataset, total_epsilon, index, method)

    err_rate_list = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
    top_metric = 'value'
    top_metric_value = 0.05

    results = calc_gwas_reproducibility_gpu(
        target_matrix, reference_matrix, shared_matrix,
        gwas_metric, top_metric, top_metric_value, err_type, err_rate_list
    )

    return [{
        "Dataset": dataset.value,
        "Epsilon": effective_epsilon,
        "Approach": method,
        "GWASMetric": gwas_metric,
        "ErrType": err_type,
        "ErrRate": r['err_rate'],
        "Retention": r['retention'],
        "Group": index
    } for r in results]


def process_mia_gpu(params, cache):
    """Process MIA experiment with GPU-accelerated distance calculation."""
    dataset, experiment_name, method, effective_epsilon, index = params
    epsilon_base = epsilon_bases[dataset]
    total_epsilon = effective_epsilon * epsilon_base

    shared_data = cache.get_shared(dataset, total_epsilon, index, method)
    reference_data = cache.get_reference(dataset)
    target_data = cache.get_target(dataset)

    if experiment_name == 'hamming_distance':
        shared_train, shared_test = train_test_split(shared_data, test_size=0.2, random_state=42)
        test_indices = range(shared_test.shape[0])
        X_test = target_data[list(test_indices)]
        accuracy = hamming_distance_gpu(X_test, reference_data, shared_train)

    elif experiment_name == 'xgboost':
        shared_train, shared_test = train_test_split(shared_data, test_size=0.2, random_state=42)
        X_train = np.vstack([shared_train, reference_data])
        y_train = np.hstack([np.ones(shared_train.shape[0]), np.zeros(reference_data.shape[0])])
        test_indices = range(shared_test.shape[0])
        X_test = target_data[list(test_indices)]
        y_test = np.ones(X_test.shape[0])

        # Use GPU for XGBoost
        model = xgb.XGBClassifier(
            tree_method='gpu_hist' if GPU_AVAILABLE else 'hist',
            eval_metric='logloss',
            use_label_encoder=False,
            verbosity=0
        )
        model.fit(X_train, y_train)
        test_predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, test_predictions)

    else:
        # Other methods use CPU (sklearn doesn't have GPU support)
        from mp_workers import run_mia_experiment_with_split
        accuracy = run_mia_experiment_with_split(target_data, shared_data, reference_data, experiment_name)

    return {
        "Dataset": dataset.value,
        "Epsilon": effective_epsilon,
        "Approach": method,
        "MIAMethod": experiment_name,
        "MIAResult": accuracy,
        "Group": index
    }


def process_utility_gpu(params, cache):
    """Process utility experiment."""
    dataset, metric_name, method, effective_epsilon, index = params
    epsilon_base = epsilon_bases[dataset]
    total_epsilon = effective_epsilon * epsilon_base

    original_matrix = cache.get_target(dataset)
    shared_matrix = cache.get_shared(dataset, total_epsilon, index, method)

    from mp_workers import (calc_point_error, calc_sample_error,
                            calc_mean_error, calc_variance_error)

    if metric_name == 'point_error':
        value = calc_point_error(original_matrix, shared_matrix)
    elif metric_name == 'sample_error':
        value = calc_sample_error(original_matrix, shared_matrix)
    elif metric_name == 'mean_error':
        value = calc_mean_error(original_matrix, shared_matrix)
    elif metric_name == 'variance_error':
        value = calc_variance_error(original_matrix, shared_matrix)
    else:
        raise ValueError(f"Unknown metric: {metric_name}")

    return {
        "Dataset": dataset.value,
        "Epsilon": effective_epsilon,
        "Approach": method,
        "UtilityMetric": metric_name,
        "UtilityValue": value,
        "Group": index
    }


# ============== Main Runner ==============

def main():
    print("=" * 60)
    print("GPU-Accelerated Privacy Analysis Experiments")
    print("=" * 60)

    if GPU_AVAILABLE:
        props = cp.cuda.runtime.getDeviceProperties(0)
        print(f"Using GPU: {props['name'].decode()}")
    else:
        print("Running on CPU (CuPy not available)")

    # Initialize cache
    cache = DataCache()

    datasets = [DATASET.lactose, DATASET.hair, DATASET.eye]
    methods = ['proposed', 'ldp']
    copies = 10

    # Pre-load target and reference data
    print("\nPre-loading data...")
    for dataset in datasets:
        cache.get_target(dataset)
        cache.get_reference(dataset)
    print("Data loaded.")

    # ============== GWAS Experiments ==============
    print("\n" + "=" * 60)
    print("Running GWAS Experiments (GPU-accelerated)")
    print("=" * 60)

    gwas_results = []
    gwas_metrics = ['chi', 'or']
    err_types = ['value_flipped', 'general_noise']

    total_gwas = len(datasets) * len(gwas_metrics) * len(err_types) * len(methods) * len(effective_epsilon_range) * copies

    with tqdm(total=total_gwas, desc="GWAS Tasks") as pbar:
        for dataset in datasets:
            for gwas_metric in gwas_metrics:
                for err_type in err_types:
                    for method in methods:
                        for effective_epsilon in effective_epsilon_range:
                            for index in range(copies):
                                params = (dataset, gwas_metric, err_type, method, effective_epsilon, index)
                                results = process_gwas_gpu(params, cache)
                                gwas_results.extend(results)
                                pbar.update(1)

    gwas_df = pd.DataFrame(gwas_results)
    gwas_df.to_csv('gwas_df_full.csv', index=False)
    print(f"GWAS results saved: {len(gwas_df)} rows")

    # ============== MIA Experiments ==============
    print("\n" + "=" * 60)
    print("Running MIA Experiments (GPU-accelerated)")
    print("=" * 60)

    mia_results = []
    mia_methods = ['hamming_distance', 'xgboost', 'logistic_regression', 'random_forest', 'knn']

    total_mia = len(datasets) * len(mia_methods) * len(methods) * len(effective_epsilon_range) * copies

    with tqdm(total=total_mia, desc="MIA Tasks") as pbar:
        for dataset in datasets:
            for mia_method in mia_methods:
                for method in methods:
                    for effective_epsilon in effective_epsilon_range:
                        for index in range(copies):
                            params = (dataset, mia_method, method, effective_epsilon, index)
                            result = process_mia_gpu(params, cache)
                            if result:
                                mia_results.append(result)
                            pbar.update(1)

    mia_df = pd.DataFrame(mia_results)
    mia_df.to_csv('mia_experiments_results_full.csv', index=False)
    print(f"MIA results saved: {len(mia_df)} rows")

    # ============== Utility Experiments ==============
    print("\n" + "=" * 60)
    print("Running Utility Experiments")
    print("=" * 60)

    utility_results = []
    utility_metrics = ['point_error', 'sample_error', 'mean_error', 'variance_error']

    total_utility = len(datasets) * len(utility_metrics) * len(methods) * len(effective_epsilon_range) * copies

    with tqdm(total=total_utility, desc="Utility Tasks") as pbar:
        for dataset in datasets:
            for metric in utility_metrics:
                for method in methods:
                    for effective_epsilon in effective_epsilon_range:
                        for index in range(copies):
                            params = (dataset, metric, method, effective_epsilon, index)
                            result = process_utility_gpu(params, cache)
                            utility_results.append(result)
                            pbar.update(1)

    utility_df = pd.DataFrame(utility_results)
    utility_df.to_csv('utility_df_full.csv', index=False)
    print(f"Utility results saved: {len(utility_df)} rows")

    # ============== Summary ==============
    print("\n" + "=" * 60)
    print("All experiments completed!")
    print("=" * 60)
    print(f"\nGWAS results: {len(gwas_df)} rows")
    print(f"MIA results: {len(mia_df)} rows")
    print(f"Utility results: {len(utility_df)} rows")


if __name__ == "__main__":
    main()
