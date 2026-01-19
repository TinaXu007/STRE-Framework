"""
Collect Detection Accuracy Metrics (TP/FP/TN/FN)

This script runs ACTUAL REGenOV validation with controlled error injection
and collects real confusion matrix metrics.

NO ESTIMATES OR HEURISTICS - All detection results come from actual REGenOV grid search.

Metrics Definition:
- TP (True Positive): Error injected AND detected (flagged)
- FN (False Negative): Error injected BUT NOT detected (trusted)
- TN (True Negative): No error AND not flagged (trusted)
- FP (False Positive): No error BUT flagged

Error Types:
- Reporting Error: Chi-square value multiplied by random factor
- Deviation Error: Chi-square value + Gaussian noise

Output:
- detection_metrics.csv: Raw TP/FP/TN/FN per experiment
- detection_summary.csv: Precision, Recall, F1 per condition
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from tqdm import tqdm
from scipy.stats import chi2_contingency
import time
import warnings

warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mp_workers import DATASET

# Import actual REGenOV functions from generate_regenov_figures
from generate_regenov_figures import (
    validate_single_snp_regenov,
    get_significant_snps,
    load_data,
    get_maf_from_row,
    compute_chi2_stat,
    get_genotype_counts
)


# ============= DATA STRUCTURES =============

@dataclass
class DetectionMetrics:
    """Track confusion matrix metrics for error detection."""
    dataset: str
    epsilon: float
    error_type: str  # 'reporting' or 'deviation' or 'none'
    error_rate: float

    # Confusion matrix
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0

    # Delta MAF tracking
    delta_mafs: List[float] = field(default_factory=list)

    @property
    def total(self):
        return self.true_positives + self.false_positives + self.true_negatives + self.false_negatives

    @property
    def precision(self):
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def recall(self):
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom > 0 else 0.0

    @property
    def f1_score(self):
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def accuracy(self):
        return (self.true_positives + self.true_negatives) / self.total if self.total > 0 else 0.0

    def to_dict(self):
        return {
            'Dataset': self.dataset,
            'Epsilon': self.epsilon,
            'Error Type': self.error_type,
            'Error Rate': self.error_rate,
            'TP': self.true_positives,
            'FP': self.false_positives,
            'TN': self.true_negatives,
            'FN': self.false_negatives,
            'Total': self.total,
            'Precision': self.precision,
            'Recall': self.recall,
            'F1': self.f1_score,
            'Accuracy': self.accuracy,
            'Avg_Delta_MAF': np.mean(self.delta_mafs) if self.delta_mafs else 0,
            'Max_Delta_MAF': max(self.delta_mafs) if self.delta_mafs else 0
        }


def inject_error(true_chi2, error_type, error_rate, seed=None):
    """
    Inject error into chi-square statistic.

    Args:
        true_chi2: Original chi-square value
        error_type: 'reporting' or 'deviation'
        error_rate: Error magnitude (beta value)
        seed: Random seed

    Returns:
        corrupted_chi2: Chi-square with injected error
    """
    if seed is not None:
        np.random.seed(seed)

    if error_type == 'reporting':
        # Reporting error: chi2_reported = chi2_true * Uniform(1-beta, 1+beta)
        multiplier = np.random.uniform(1 - error_rate, 1 + error_rate)
        return max(0.001, true_chi2 * multiplier)
    elif error_type == 'deviation':
        # Deviation error: chi2_reported = chi2_true + N(0, beta)
        return max(0.001, true_chi2 + np.random.normal(0, error_rate))
    else:
        return true_chi2


def run_detection_experiment(dataset, error_types, error_rates,
                              gwas_method_type='chi2', n_trials=3,
                              decimal_digits=6, maf_threshold=0.05,
                              max_snps=30, seed=42):
    """
    Run detection experiments with controlled error injection using ACTUAL REGenOV.

    This uses the real validate_single_snp_regenov function which:
    - Performs actual grid search to find matching case rows
    - Computes actual delta-MAF from reconstructed vs reported MAF
    - Makes detection decision based on real comparison

    Args:
        dataset: DATASET enum value
        error_types: List of error types ('reporting', 'deviation', 'none')
        error_rates: List of error rates (beta values)
        gwas_method_type: 'chi2' or 'odds'
        n_trials: Number of trials per condition
        decimal_digits: Precision for REGenOV matching
        maf_threshold: Maximum acceptable delta-MAF
        max_snps: Maximum SNPs to test (for time management)
        seed: Base random seed

    Returns:
        List[DetectionMetrics]: Detection metrics for each condition
    """
    print(f"\nRunning ACTUAL detection experiments for {dataset.name}...")

    # Load data using the actual function from generate_regenov_figures
    try:
        target, reference = load_data(dataset)
    except FileNotFoundError as e:
        print(f"  Error loading data: {e}")
        return []

    # Get significant SNPs using actual function
    print(f"  Finding significant SNPs...")
    significant_snps = get_significant_snps(target, reference, max_snps=max_snps)
    n_snps = len(significant_snps)
    print(f"  Found {n_snps} significant SNPs for testing")

    if n_snps == 0:
        return []

    all_metrics = []

    for error_type in error_types:
        for error_rate in error_rates:
            # Skip incompatible combinations
            if error_type == 'none' and error_rate > 0:
                continue
            if error_type != 'none' and error_rate == 0:
                continue

            print(f"  Testing error={error_type}, rate={error_rate}")

            # Aggregate metrics across trials
            metrics = DetectionMetrics(
                dataset=dataset.name,
                epsilon=0,  # Not used for detection metrics
                error_type=error_type,
                error_rate=error_rate
            )

            for trial in range(n_trials):
                trial_seed = seed + trial * 1000

                for snp_idx, snp_info in enumerate(tqdm(significant_snps,
                                                         desc=f"    Trial {trial+1}/{n_trials}",
                                                         leave=False)):
                    true_chi2 = snp_info['true_chi2']
                    true_maf = snp_info['true_maf']
                    control_row = snp_info['control_row']
                    n_cases = snp_info['n_cases']

                    # Determine if we inject an error
                    error_injected = (error_type != 'none' and error_rate > 0)

                    if error_injected:
                        reported_chi2 = inject_error(true_chi2, error_type, error_rate,
                                                     seed=trial_seed + snp_idx)
                    else:
                        reported_chi2 = true_chi2

                    # Run ACTUAL REGenOV validation (real grid search)
                    is_flagged, delta_maf, reconstructed_maf, elapsed = validate_single_snp_regenov(
                        reported_chi2=reported_chi2,
                        true_maf=true_maf,
                        control_row=control_row,
                        n_cases=n_cases,
                        gwas_method_type=gwas_method_type,
                        decimal_digits=decimal_digits,
                        maf_threshold=maf_threshold,
                        track_timing=False
                    )

                    # Track delta MAF
                    if delta_maf is not None:
                        metrics.delta_mafs.append(delta_maf)

                    # Update confusion matrix
                    if error_injected:
                        if is_flagged:
                            metrics.true_positives += 1
                        else:
                            metrics.false_negatives += 1
                    else:
                        if is_flagged:
                            metrics.false_positives += 1
                        else:
                            metrics.true_negatives += 1

            all_metrics.append(metrics)
            print(f"    TP={metrics.true_positives}, FP={metrics.false_positives}, "
                  f"TN={metrics.true_negatives}, FN={metrics.false_negatives}, "
                  f"Precision={metrics.precision:.3f}, Recall={metrics.recall:.3f}")

    return all_metrics


def collect_all_metrics():
    """Collect ACTUAL detection metrics for all datasets using real REGenOV."""
    print("=" * 60)
    print("Collecting Detection Accuracy Metrics")
    print("Using ACTUAL REGenOV grid search (no estimates)")
    print("=" * 60)

    datasets = [DATASET.lactose, DATASET.hair, DATASET.eye]
    error_types = ['none', 'reporting', 'deviation']
    error_rates = [0.0, 0.01, 0.05, 0.1, 0.5]

    all_metrics = []
    start_time = time.time()

    for dataset in datasets:
        metrics = run_detection_experiment(
            dataset=dataset,
            error_types=error_types,
            error_rates=error_rates,
            gwas_method_type='chi2',
            n_trials=2,  # Reduced for time; increase for publication
            decimal_digits=6,
            maf_threshold=0.05,
            max_snps=30,  # Reduced for time; increase for publication
            seed=42
        )
        all_metrics.extend(metrics)

    total_time = time.time() - start_time
    print(f"\nTotal experiment time: {total_time:.1f} seconds")

    # Convert to DataFrames
    raw_df = pd.DataFrame([m.to_dict() for m in all_metrics])

    # Create summary by grouping
    summary_df = raw_df.groupby(['Dataset', 'Error Type', 'Error Rate']).agg({
        'TP': 'sum',
        'FP': 'sum',
        'TN': 'sum',
        'FN': 'sum',
        'Precision': 'mean',
        'Recall': 'mean',
        'F1': 'mean',
        'Accuracy': 'mean',
        'Avg_Delta_MAF': 'mean',
        'Max_Delta_MAF': 'max'
    }).reset_index()

    # Save results
    output_dir = Path(__file__).parent.parent / 'tables'
    output_dir.mkdir(exist_ok=True)

    raw_path = output_dir / 'detection_metrics.csv'
    raw_df.to_csv(raw_path, index=False)
    print(f"\nSaved raw metrics: {raw_path}")

    summary_path = output_dir / 'detection_summary.csv'
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("Detection Metrics Summary (ACTUAL REGenOV Results)")
    print("=" * 60)

    print("\n--- By Error Type ---")
    by_error = raw_df.groupby('Error Type')[['Precision', 'Recall', 'F1', 'Avg_Delta_MAF']].mean()
    print(by_error.to_string())

    print("\n--- By Dataset ---")
    by_dataset = raw_df.groupby('Dataset')[['Precision', 'Recall', 'F1']].mean()
    print(by_dataset.to_string())

    print("\n--- Overall ---")
    overall = raw_df[['Precision', 'Recall', 'F1']].mean()
    print(f"Precision: {overall['Precision']:.3f}")
    print(f"Recall: {overall['Recall']:.3f}")
    print(f"F1 Score: {overall['F1']:.3f}")

    # Verify: TP + FN + TN + FP = Total SNPs tested
    total_check = raw_df[['TP', 'FP', 'TN', 'FN', 'Total']].sum()
    print(f"\n--- Verification ---")
    print(f"Total TP: {int(total_check['TP'])}")
    print(f"Total FP: {int(total_check['FP'])}")
    print(f"Total TN: {int(total_check['TN'])}")
    print(f"Total FN: {int(total_check['FN'])}")
    print(f"Sum: {int(total_check['TP'] + total_check['FP'] + total_check['TN'] + total_check['FN'])}")
    print(f"Recorded Total: {int(total_check['Total'])}")

    return raw_df, summary_df


if __name__ == '__main__':
    collect_all_metrics()
