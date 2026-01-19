"""
Standalone script to run GWAS, MIA, and Utility experiments.
Based on the Data Sharing Approach notebook.
"""

import os
import sys
import multiprocessing
import pandas as pd
from tqdm import tqdm
import numpy as np

# Add scripts directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'scripts'))

# Import worker functions from external module
from mp_workers import (
    process_combination,
    process_mia_experiment,
    DATASET,
    epsilon_bases,
    load_target_data,
    load_shared_data,
    calc_point_error,
    calc_sample_distance,
    calc_mean_error,
    calc_variance_error
)

# Epsilon range
effective_epsilon_range = [0.01, 0.05, 0.1, 0.5, 1, 5, 10, 50, 100]


def run_gwas_experiments():
    """Run GWAS experiments using multiprocessing."""
    print("=" * 60)
    print("Running GWAS Experiments")
    print("=" * 60)

    num_workers = min(multiprocessing.cpu_count(), 12)
    print(f"Using {num_workers} workers")

    all_results = []
    tasks = []

    for dataset in [DATASET.lactose, DATASET.hair, DATASET.eye]:
        epsilon_base = epsilon_bases[dataset]
        for gwas_metric in ["chi2", "odds"]:
            for error_type in ["flipping", "noise"]:
                for method in ["ldp", "proposed"]:
                    for effective_epsilon in effective_epsilon_range:
                        total_epsilon = effective_epsilon * epsilon_base
                        for index in range(10):
                            tasks.append((dataset, gwas_metric, error_type, method, effective_epsilon, total_epsilon, index))

    print(f"Total GWAS tasks: {len(tasks)}")

    with multiprocessing.Pool(num_workers) as pool:
        with tqdm(total=len(tasks), desc="GWAS Tasks") as pbar:
            for result_batch in pool.imap_unordered(process_combination, tasks):
                all_results.extend(result_batch)
                pbar.update(1)

    gwas_df = pd.DataFrame(all_results)
    output_path = "outputs/results/gwas_df_full.csv"
    gwas_df.to_csv(output_path, index=False)
    print(f"GWAS results saved to {output_path}")
    return gwas_df


def run_mia_experiments():
    """Run MIA experiments using multiprocessing."""
    print("\n" + "=" * 60)
    print("Running MIA Experiments")
    print("=" * 60)

    num_workers = min(multiprocessing.cpu_count(), 12)
    print(f"Using {num_workers} workers")

    experiment_names = [
        "hamming_distance",
        "xgboost",
        "decision_tree",
        "random_forest",
        "svm"
    ]

    results = []
    tasks = []

    for dataset in [DATASET.hair, DATASET.lactose, DATASET.eye]:
        for experiment_name in experiment_names:
            for method in ["ldp", "proposed"]:
                epsilon_base = epsilon_bases[dataset]
                for effective_epsilon in effective_epsilon_range:
                    total_epsilon = effective_epsilon * epsilon_base
                    for index in range(10):
                        tasks.append((dataset, experiment_name, method, effective_epsilon, total_epsilon, index))

    print(f"Total MIA tasks: {len(tasks)}")

    with multiprocessing.Pool(num_workers) as pool:
        with tqdm(total=len(tasks), desc="MIA Tasks") as pbar:
            for result in pool.imap_unordered(process_mia_experiment, tasks):
                if result is not None:
                    results.append(result)
                pbar.update(1)

    mia_df = pd.DataFrame(results)
    output_path = "outputs/results/mia_experiments_results_full.csv"
    mia_df.to_csv(output_path, index=False)
    print(f"MIA results saved to {output_path}")
    return mia_df


def run_utility_experiments():
    """Run utility experiments (single-threaded, faster)."""
    print("\n" + "=" * 60)
    print("Running Utility Experiments")
    print("=" * 60)

    experiment_names = {
        "point_error": calc_point_error,
        "calc_sample_distance": calc_sample_distance,
        "mean_error": calc_mean_error,
        "variance_error": calc_variance_error
    }

    utility_results = []
    datasets = [DATASET.hair, DATASET.lactose, DATASET.eye]

    total_tasks = len(datasets) * len(experiment_names) * 2 * len(effective_epsilon_range) * 10

    with tqdm(total=total_tasks, desc="Utility Tasks") as pbar:
        for dataset in datasets:
            original_matrix = load_target_data(dataset)
            for experiment_name, experiment_function in experiment_names.items():
                for method in ["ldp", "proposed"]:
                    epsilon_base = epsilon_bases[dataset]
                    for effective_epsilon in effective_epsilon_range:
                        total_epsilon = effective_epsilon * epsilon_base
                        for index in range(10):
                            try:
                                shared_matrix = load_shared_data(dataset, total_epsilon, index=index, method=method)
                                utility_result = experiment_function(original_matrix, shared_matrix)

                                utility_entry = {
                                    "Dataset": dataset.value,
                                    "Epsilon": effective_epsilon,
                                    "Approach": method,
                                    "Utility Metric": experiment_name,
                                    "Utility": utility_result
                                }
                                utility_results.append(utility_entry)
                            except Exception as e:
                                print(f"Error: {dataset.value}, {experiment_name}, {method}, eps={effective_epsilon}, idx={index}: {e}")
                            pbar.update(1)

    utility_df = pd.DataFrame(utility_results)
    output_path = "outputs/results/utility_df_full.csv"
    utility_df.to_csv(output_path, index=False)
    print(f"Utility results saved to {output_path}")
    return utility_df


if __name__ == '__main__':
    print("=" * 60)
    print("Privacy Analysis Experiments Runner")
    print("=" * 60)

    # Run all experiments
    gwas_df = run_gwas_experiments()
    mia_df = run_mia_experiments()
    utility_df = run_utility_experiments()

    print("\n" + "=" * 60)
    print("All experiments completed!")
    print("=" * 60)
    print(f"GWAS results: {len(gwas_df)} rows")
    print(f"MIA results: {len(mia_df)} rows")
    print(f"Utility results: {len(utility_df)} rows")
