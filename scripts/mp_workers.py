"""
Multiprocessing worker functions for GWAS and MIA experiments.
This module is required for Windows multiprocessing compatibility.
"""

import os
import math
import warnings
from enum import Enum
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm
from scipy.spatial.distance import cityblock

import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


class DATASET(Enum):
    hair = 'hair'
    lactose = 'lactose'
    eye = 'eye'


VALID_DATASETS = {d.value for d in DATASET}

epsilon_bases = {
    DATASET.lactose: 9091,
    DATASET.hair: 9389,
    DATASET.eye: 28396
}


def _validate_data_path(file_path, description="file"):
    """Validate that a data file exists and return the path."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data {description} not found: '{file_path}'")
    return file_path


def load_target_data(dataset, snp_count=0, idx=0):
    """Loads target data for the specified dataset, SNP count, and index."""
    df = load_target_dataframe(dataset, snp_count, idx)
    return df.values


def load_target_dataframe(dataset, snp_count, idx):
    """Loads target dataframe based on dataset, SNP count, and index."""
    if snp_count:
        file_path = f'data/cleansed/{dataset.value}/data_{snp_count}_{idx}.csv'
    else:
        file_path = f'data/cleansed/{dataset.value}/data.csv'
    _validate_data_path(file_path, "target data file")
    return pd.read_csv(file_path, index_col=0)


def load_reference_data(dataset, snp_count=0, idx=0):
    """Loads reference data for the specified dataset, SNP count, and index."""
    df = load_reference_dataframe(dataset, snp_count, idx)
    return df.values


def load_reference_dataframe(dataset, snp_count, idx):
    """Loads reference dataframe based on dataset, SNP count, and index."""
    if snp_count:
        file_path = f'data/cleansed/{dataset.value}/reference_{snp_count}_{idx}.csv'
    else:
        file_path = f'data/cleansed/{dataset.value}/reference.csv'
    _validate_data_path(file_path, "reference data file")
    return pd.read_csv(file_path, index_col=0)


def load_shared_data(dataset, epsilon, snp_count=0, index=0, method='proposed'):
    """Loads shared data based on the specified method, epsilon, SNP count, and index."""
    if method == 'proposed':
        if snp_count:
            file_path = f'data/proposed/{dataset.value}/{epsilon:.4f}_{snp_count}_{index}.npy'
        else:
            file_path = f'data/proposed/{dataset.value}/{epsilon:.4f}_{index}.npy'
        _validate_data_path(file_path, "proposed shared data")
        return np.load(file_path)
    elif method == 'privbayes':
        file_path = f'data/{method}/{dataset.value}_{epsilon:.4f}_{snp_count}_{index}.csv'
        _validate_data_path(file_path, "privbayes shared data")
        return pd.read_csv(file_path, index_col=0).values
    elif method == 'dpsyn':
        file_path = f'data/{method}/{dataset.value}_{epsilon:.4f}_{snp_count}_{index}.csv'
        _validate_data_path(file_path, "dpsyn shared data")
        return pd.read_csv(file_path).values[:, :-1]
    elif method in ['ldp', 'ldp_pp']:
        if snp_count:
            file_path = f'data/{method}/{dataset.value}/{epsilon:.4f}_{snp_count}_{index}.npy'
        else:
            file_path = f'data/{method}/{dataset.value}/{epsilon:.4f}_{index}.npy'
        _validate_data_path(file_path, f"{method} shared data")
        return np.load(file_path)
    elif method == 'gan':
        if snp_count:
            file_path = f'data/gan/{dataset.value}/{epsilon:.4f}_{snp_count}_{index}.npy'
        else:
            file_path = f'data/gan/{dataset.value}/{epsilon:.4f}_{index}.npy'
        _validate_data_path(file_path, "gan shared data")
        return np.load(file_path)
    else:
        raise ValueError(f"Unknown method: {method}")


def count(records):
    count_dict = Counter(records)
    return count_dict[0], count_dict[1], count_dict[2]


def get_significant_snps(p_values, top_metric, top_metric_value):
    if top_metric == 'ratio':
        num_top_snps = int(len(p_values) * top_metric_value)
        indices = np.argsort(p_values)[:num_top_snps]
    elif top_metric == 'threshold':
        indices = np.where(p_values < top_metric_value)[0]
    else:
        raise ValueError("Invalid top_metric. Use 'ratio' or 'threshold'.")
    return {i: p_values[i] for i in indices}


def report_error_p_values_on_column_shift_error(p_values, error_rate, top_metric, top_metric_value):
    snps = get_significant_snps(p_values, top_metric, top_metric_value)
    indices = list(snps.keys())
    num_errors = int(len(indices) * error_rate)
    error_indices = np.random.choice(indices, num_errors, replace=False)

    reported_snps = {}
    for idx in indices:
        if idx in error_indices:
            shift_direction = np.random.choice([-1, 1])
            new_idx = idx + shift_direction
            if new_idx < 0:
                new_idx = len(p_values) - 1
            elif new_idx >= len(p_values):
                new_idx = 0
            reported_snps[new_idx] = snps[idx]
        else:
            reported_snps[idx] = snps[idx]
    return reported_snps


def report_error_p_values_on_value_flipped_error(p_values, error_rate, top_metric, top_metric_value):
    total_snps = len(p_values)
    num_errors = int(total_snps * error_rate)
    all_indices = np.arange(total_snps)
    error_indices = np.random.choice(all_indices, num_errors, replace=False)
    p_values_with_errors = p_values.copy()
    p_values_with_errors[error_indices] = np.random.uniform(0, 1, num_errors)
    reported_snps = get_significant_snps(p_values_with_errors, top_metric, top_metric_value)
    return reported_snps


def report_error_p_values_on_general_noise_error(p_values, error_rate, top_metric, top_metric_value):
    noise = np.random.normal(loc=0, scale=error_rate, size=len(p_values))
    p_values_with_errors = p_values + noise
    p_values_with_errors = np.clip(p_values_with_errors, 0, 1)
    reported_snps = get_significant_snps(p_values_with_errors, top_metric, top_metric_value)
    return reported_snps


def calc_chi_pvalues(matrix_a, matrix_b):
    """Calculate chi-square p-values for each column (SNP) between two matrices."""
    if matrix_a is None or matrix_b is None:
        raise ValueError("Input matrices cannot be None")
    if matrix_a.ndim != 2 or matrix_b.ndim != 2:
        raise ValueError(f"Matrices must be 2D. Got matrix_a: {matrix_a.ndim}D, matrix_b: {matrix_b.ndim}D")
    if matrix_a.shape[1] != matrix_b.shape[1]:
        raise ValueError(f"Matrices must have same number of columns. Got {matrix_a.shape[1]} vs {matrix_b.shape[1]}")

    p_values = []
    for j in range(matrix_a.shape[1]):
        case_count = count(matrix_a[:, j])
        ctrl_count = count(matrix_b[:, j])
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

        except ValueError:
            p_values.append(1.0)
        except Exception:
            p_values.append(1.0)

    return np.array(p_values)


def calc_or_pvalues(matrix_a, matrix_b):
    """Calculate odds ratio p-values for each column (SNP) between two matrices."""
    if matrix_a is None or matrix_b is None:
        raise ValueError("Input matrices cannot be None")
    if matrix_a.ndim != 2 or matrix_b.ndim != 2:
        raise ValueError(f"Matrices must be 2D. Got matrix_a: {matrix_a.ndim}D, matrix_b: {matrix_b.ndim}D")
    if matrix_a.shape[1] != matrix_b.shape[1]:
        raise ValueError(f"Matrices must have same number of columns. Got {matrix_a.shape[1]} vs {matrix_b.shape[1]}")

    p_values = []
    for j in range(matrix_a.shape[1]):
        dtr_case, dtr_ctrl = count(matrix_a[:, j]), count(matrix_b[:, j])
        dtr_case, dtr_ctrl = [x + 0.5 for x in dtr_case], [x + 0.5 for x in dtr_ctrl]

        try:
            odd_ratio = (dtr_ctrl[0] * (dtr_case[1] + dtr_case[2])) / (dtr_case[0] * (dtr_ctrl[1] + dtr_ctrl[2]))
            se_ln_or = math.sqrt(1 / (dtr_case[1] + dtr_case[2]) + 1 / dtr_case[0] + 1 / (dtr_ctrl[1] + dtr_ctrl[2]) + 1 / dtr_ctrl[0])
            z_value = math.log(odd_ratio) / se_ln_or
            p_value = norm.sf(abs(z_value)) * 2

            if np.isnan(p_value) or np.isinf(p_value):
                p_value = 1.0
        except (ZeroDivisionError, ValueError):
            p_value = 1.0

        p_values.append(p_value)
    return np.array(p_values)


def calc_gwas_reproducibility(target_matrix, reference_matrix, original_matrix, gwas_metric,
                              error_type='shifting', error_rate=0.05,
                              top_metric='ratio', top_metric_value=0.05,
                              tolerance_factor=0.8):
    if gwas_metric == "chi2":
        gwas_function = calc_chi_pvalues
    elif gwas_metric == "odds":
        gwas_function = calc_or_pvalues
    else:
        raise ValueError(f"Unknown gwas_metric: {gwas_metric}. Use 'chi2' or 'odds'.")

    p_values = gwas_function(original_matrix, reference_matrix)

    if error_type == 'shifting':
        report_snps = report_error_p_values_on_column_shift_error(p_values, error_rate, top_metric, top_metric_value)
    elif error_type == 'flipping':
        report_snps = report_error_p_values_on_value_flipped_error(p_values, error_rate, top_metric, top_metric_value)
    elif error_type == 'noise':
        report_snps = report_error_p_values_on_general_noise_error(p_values, error_rate, top_metric, top_metric_value)
    else:
        raise ValueError(f"Unknown error type: {error_type}")

    dp_p_values = gwas_function(target_matrix, reference_matrix)

    if top_metric == 'ratio':
        significant_snps_dp = get_significant_snps(dp_p_values, top_metric='ratio', top_metric_value=top_metric_value / tolerance_factor)
    elif top_metric == 'threshold':
        significant_snps_dp = get_significant_snps(dp_p_values, top_metric='threshold', top_metric_value=top_metric_value / tolerance_factor)
    else:
        raise ValueError("Invalid top_metric. Use 'ratio' or 'threshold'.")

    report_snps_indices = set(report_snps.keys())
    significant_snps_dp_indices = set(significant_snps_dp.keys())
    retained_snps = report_snps_indices.intersection(significant_snps_dp_indices)
    retention_ratio = len(retained_snps) / len(report_snps_indices) if len(report_snps_indices) > 0 else 0

    return retention_ratio


# ============== GWAS Worker Function ==============

def process_combination(params):
    """Function to compute GWAS reproducibility for a given combination of parameters."""
    dataset, gwas_metric, error_type, method, effective_epsilon, total_epsilon, index = params

    original_matrix = load_target_data(dataset)
    reference_matrix = load_reference_data(dataset)
    target_matrix = load_shared_data(dataset, total_epsilon, index=index, method=method)

    results = []

    res_0 = calc_gwas_reproducibility(
        target_matrix,
        reference_matrix,
        original_matrix,
        gwas_metric,
        error_type=error_type,
        error_rate=0.0,
        top_metric="threshold",
        top_metric_value=0.05,
        tolerance_factor=0.8
    )

    results.append({
        "Dataset": dataset.value,
        "GWAS Type": gwas_metric,
        "Error Type": error_type,
        "Error Rate": 0.0,
        "Approach": method,
        "Epsilon": effective_epsilon,
        "Retention Ratio": res_0
    })

    for error_rate in [x / 10 for x in range(1, 11)]:
        res = calc_gwas_reproducibility(
            target_matrix,
            reference_matrix,
            original_matrix,
            gwas_metric,
            error_type=error_type,
            error_rate=error_rate,
            top_metric="threshold",
            top_metric_value=0.05,
            tolerance_factor=0.8
        )

        results.append({
            "Dataset": dataset.value,
            "GWAS Type": gwas_metric,
            "Error Type": error_type,
            "Error Rate": error_rate,
            "Approach": method,
            "Epsilon": effective_epsilon,
            "Retention Ratio": abs(res_0 - res)
        })

    return results


# ============== MIA Helper Functions ==============

def get_prob(arr):
    counts = count(arr)
    return [c / sum(counts) for c in counts]


def get_probs(matrix):
    return np.array([get_prob(matrix[:, i]) for i in range(matrix.shape[1])])


def get_maf(matrix):
    return np.array([(2 * x[2] + x[1]) / 2 for x in get_probs(matrix)])


def log_likelihood_test(sample, case_mafs, control_mafs):
    score = 0
    for i, x in enumerate(sample):
        if 0.05 < case_mafs[i] < 1 and 0 < control_mafs[i] < 1:
            delta = x * math.log(case_mafs[i] / control_mafs[i]) + (1 - x) * math.log((1 - case_mafs[i]) / (1 - control_mafs[i]))
            score += delta
    return score


def get_lrt_threshold(control_matrix, case_mafs, control_mafs, err_rate=0.05):
    scores = [log_likelihood_test(control_matrix[i], case_mafs, control_mafs) for i in range(control_matrix.shape[0])]
    return sorted(scores)[int(len(scores) * (1 - err_rate))]


def calc_log_likelihood_infr_power(case_matrix, control_matrix, dp_matrix, err_rate=0.05):
    case_mafs = get_maf(dp_matrix)
    control_mafs = get_maf(control_matrix)
    threshold = get_lrt_threshold(control_matrix, case_mafs, control_mafs, err_rate)
    scores = [log_likelihood_test(case_matrix[i], case_mafs, control_mafs) for i in range(case_matrix.shape[0])]
    return np.count_nonzero(np.array(scores) > threshold) / len(scores)


def get_hd(entry1, entry2):
    return np.sum(np.abs(entry1 - entry2))


def get_min_hd(target, group):
    return min(get_hd(target, group[idx, :]) for idx in range(group.shape[0]))


def hamming_distance(case_matrix, control_matrix, dp_matrix, err_rate=0.05):
    hd = np.array([get_min_hd(control_matrix[idx], dp_matrix) for idx in range(control_matrix.shape[0])])
    gamma_hd = sorted(hd, reverse=True)[int((1 - err_rate) * len(hd)) - 1]
    eval_results = np.array([get_min_hd(case_matrix[idx], dp_matrix) for idx in range(case_matrix.shape[0])])
    return np.count_nonzero(eval_results < gamma_hd) / len(eval_results)


def run_mia_experiment_with_split(target_data, shared_data, reference_data, experiment_name):
    """Run MIA experiment with train/test split."""

    if experiment_name in ['hamming_distance', 'log_likelihood']:
        if experiment_name == 'hamming_distance':
            shared_train, shared_test = train_test_split(shared_data, test_size=0.2, random_state=42)
            test_indices = range(shared_test.shape[0])
            X_test = target_data[list(test_indices)]
            accuracy = hamming_distance(X_test, reference_data, shared_train)

        elif experiment_name == 'log_likelihood':
            shared_train, shared_test = train_test_split(shared_data, test_size=0.2, random_state=42)
            test_indices = range(shared_test.shape[0])
            X_test = target_data[list(test_indices)]
            accuracy = calc_log_likelihood_infr_power(X_test, reference_data, shared_train)

        return accuracy

    else:
        shared_train, shared_test = train_test_split(shared_data, test_size=0.2, random_state=42)
        X_train = np.vstack([shared_train, reference_data])
        y_train = np.hstack([np.ones(shared_train.shape[0]), np.zeros(reference_data.shape[0])])

        test_indices = range(shared_test.shape[0])
        X_test = target_data[list(test_indices)]
        y_test = np.ones(X_test.shape[0])

        if experiment_name == 'logistic_regression':
            model = LogisticRegression().fit(X_train, y_train)
        elif experiment_name == 'xgboost':
            model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss').fit(X_train, y_train)
        elif experiment_name == 'decision_tree':
            model = DecisionTreeClassifier().fit(X_train, y_train)
        elif experiment_name == 'knn':
            model = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train)
        elif experiment_name == 'random_forest':
            model = RandomForestClassifier(max_depth=2).fit(X_train, y_train)
        elif experiment_name == 'svm':
            model = make_pipeline(StandardScaler(), SVC(gamma='auto')).fit(X_train, y_train)
        else:
            raise ValueError(f"Unknown experiment name: {experiment_name}")

        test_predictions = model.predict(X_test)
        test_predictions = (test_predictions > 0.5).astype(int)
        test_membership_accuracy = accuracy_score(y_test, test_predictions)
        return test_membership_accuracy


# ============== MIA Worker Function ==============

def process_mia_experiment(params):
    """Function to process a single MIA experiment in parallel."""
    dataset, experiment_name, method, effective_epsilon, total_epsilon, index = params

    # Skip neural network for non-eye datasets (requires TensorFlow)
    if experiment_name == "nn" and dataset != DATASET.eye:
        return None

    shared_data = load_shared_data(dataset, epsilon=total_epsilon, index=index, method=method)
    reference_data = load_reference_data(dataset)
    target_data = load_target_data(dataset)

    mia_result = run_mia_experiment_with_split(target_data, shared_data, reference_data, experiment_name)

    return {
        "Dataset": dataset.value,
        "Epsilon": effective_epsilon,
        "Approach": method,
        "MIAMethod": experiment_name,
        "MIAResult": mia_result,
        "Group": index
    }


# ============== Utility Functions ==============

def calc_point_error(data_matrix, dp_matrix):
    return np.mean(data_matrix != dp_matrix)


def calc_sample_distance(data_matrix, dp_matrix):
    distances = [cityblock(data_matrix[i], dp_matrix[i]) / data_matrix.shape[1] for i in range(data_matrix.shape[0])]
    return np.mean(distances)


def calc_mean_error(data_matrix, dp_matrix):
    return np.abs(np.mean(dp_matrix, axis=0) - np.mean(data_matrix, axis=0)).mean()


def calc_variance_error(data_matrix, dp_matrix):
    return np.abs(np.var(dp_matrix, axis=0) - np.var(data_matrix, axis=0)).mean()
