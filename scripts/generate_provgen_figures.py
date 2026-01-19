"""
Generate PROVGEN Detection Accuracy Figures for Data Sharing Paper.
Matches the style of REGenOV Figures 3-5 but for PROVGEN mechanism.

PROVGEN Detection Methodology:
1. Large Drift Detection: actual_retention << expected_retention -> FLAGGED
2. Confidence Interval Detection: observed_chi2 outside [CI_low, CI_high] -> REGENOV_NEEDED

Error Injection Model (applied to reported chi-square statistics):
- Reporting Error (beta_r): chi2_reported = chi2_true * Uniform(1-beta_r, 1+beta_r)
- Deviation Error (beta_d): chi2_reported = chi2_true + N(0, beta_d)

Paper-Claimed Metrics:
- Detection Accuracy = detected errors / total injected errors
- SNP Retention Rate Difference

Usage:
    python generate_provgen_figures.py
    python generate_provgen_figures.py --output figures_provgen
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
from scipy.stats import chi2_contingency, norm, chi2 as chi2_dist
from tqdm import tqdm
import json
import time
from dataclasses import dataclass, field, asdict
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

EPSILON_COLORS = {
    1: '#d62728',   # Red
    3: '#9467bd',   # Purple
    10: '#2ca02c',  # Green
}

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
            'per_dataset_times': self.per_dataset_times,
            'per_method_times': self.per_method_times
        }


@dataclass
class DecisionFlowTracker:
    """Track decision flow: PROVGEN CI check → REGenOV → final decision."""
    trusted_by_provgen: int = 0  # Passed PROVGEN CI check
    needs_regenov: int = 0       # Failed PROVGEN CI check, needs REGenOV
    trusted_by_regenov: int = 0  # Passed REGenOV after failing PROVGEN
    flagged: int = 0             # Failed both checks

    def record_provgen_trusted(self):
        self.trusted_by_provgen += 1

    def record_needs_regenov(self):
        self.needs_regenov += 1

    def record_regenov_result(self, is_flagged: bool):
        if is_flagged:
            self.flagged += 1
        else:
            self.trusted_by_regenov += 1

    def get_summary(self) -> dict:
        total = self.trusted_by_provgen + self.needs_regenov
        return {
            'total_snps': total,
            'trusted_by_provgen': self.trusted_by_provgen,
            'needs_regenov': self.needs_regenov,
            'trusted_by_regenov': self.trusted_by_regenov,
            'flagged': self.flagged,
            'provgen_pass_rate': self.trusted_by_provgen / total if total > 0 else 0,
            'final_flagged_rate': self.flagged / total if total > 0 else 0
        }


# Global trackers
timing_results = TimingResults()
decision_flow = DecisionFlowTracker()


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
    maf = (case_row[2] * 2 + case_row[1]) / total_alleles
    return maf


def compute_chi2_stat(case_row, control_row, pseudocount=0.5):
    """Compute chi-square statistic for a 2x3 contingency table."""
    table = np.array([case_row, control_row])
    zero_columns = np.where((table[0] == 0) & (table[1] == 0))[0]
    if len(zero_columns) > 0:
        table = table + pseudocount
    chi2, p_value, _, _ = chi2_contingency(table, correction=False)
    return chi2, p_value


def get_genotype_counts(snp_column):
    """Get genotype counts [count_0, count_1, count_2] from raw SNP column."""
    counts = Counter(snp_column)
    return [counts.get(0, 0), counts.get(1, 0), counts.get(2, 0)]


def estimate_snp_distribution(maf):
    """Estimate genotype distribution based on MAF using Hardy-Weinberg Equilibrium."""
    p = maf
    q = 1 - p
    genotype_probs = [q**2, 2*p*q, p**2]
    return genotype_probs


def synthesize_case_row_from_maf(maf, n_cases):
    """Generate a case row using Dirichlet sampling based on estimated SNP genotype distribution."""
    genotype_probs = estimate_snp_distribution(maf)
    # Ensure non-zero probabilities
    genotype_probs = [max(0.001, p) for p in genotype_probs]
    sampled_case_row = np.random.dirichlet(np.array(genotype_probs) * 10) * n_cases
    case_row = np.round(sampled_case_row).astype(int)
    diff = n_cases - sum(case_row)
    max_idx = np.argmax(case_row)
    case_row[max_idx] += diff
    return list(case_row)


def randomized_response(snp_values, epsilon):
    """Apply randomized response to SNP values for differential privacy."""
    p = np.exp(epsilon) / (np.exp(epsilon) + 2)
    noisy_snp = np.array([
        val if np.random.random() < p else np.random.choice([0, 1, 2])
        for val in snp_values
    ])
    return noisy_snp


def apply_randomized_response_to_cases(case_row, epsilon):
    """Expand case row and apply randomized response to each SNP value."""
    expanded_cases = []
    for i, count in enumerate(case_row):
        expanded_cases.extend([i] * count)
    noisy_cases = randomized_response(expanded_cases, epsilon)
    unique, counts = np.unique(noisy_cases, return_counts=True)
    noisy_case_row = np.zeros(3, dtype=int)
    for u, c in zip(unique, counts):
        noisy_case_row[int(u)] = c
    return list(noisy_case_row)


def simulate_chi2_with_confidence(n_cases, maf, epsilon, control_row,
                                   trials=1000, confidence_level=0.95):
    """Run chi-square simulations with randomized response and compute confidence intervals."""
    chi2_stats = []
    for _ in range(trials):
        case_row = synthesize_case_row_from_maf(maf, n_cases)
        noisy_case_row = apply_randomized_response_to_cases(case_row, epsilon)
        chi2_stat, _ = compute_chi2_stat(noisy_case_row, control_row)
        chi2_stats.append(chi2_stat)

    mean_chi2 = np.mean(chi2_stats)
    std_chi2 = np.std(chi2_stats)
    z_score = norm.ppf(confidence_level)
    high_confidence_range = (max(0, mean_chi2 - z_score * std_chi2), mean_chi2 + z_score * std_chi2)
    low_confidence_range = (max(0, mean_chi2 - 3 * std_chi2), mean_chi2 + 3 * std_chi2)
    return chi2_stats, high_confidence_range, low_confidence_range


# ============= DATA LOADING =============

def load_data(dataset):
    """Load original target (cases) and reference (controls) data."""
    target = pd.read_csv(f'data/cleansed/{dataset.name}/data.csv', index_col=0).values
    reference = pd.read_csv(f'data/cleansed/{dataset.name}/reference.csv', index_col=0).values
    return target, reference


def get_significant_snps(target, reference, alpha=0.05, max_snps=100):
    """Get significant SNPs for testing."""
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


# ============= PROVGEN DETECTION FUNCTIONS =============

def validate_single_snp_provgen(reported_chi2, true_chi2, control_row, n_cases, epsilon,
                                 confidence_level=0.95, trials=500, track_timing=True):
    """
    Run PROVGEN validation on a single SNP.

    PROVGEN Detection Logic:
    1. Compute expected chi2 distribution under DP
    2. Check if reported chi2 is within confidence interval
    3. If outside interval -> needs REGenOV validation (potential error)

    Args:
        reported_chi2: The reported chi-square statistic (possibly corrupted)
        true_chi2: The true chi-square statistic (for computing MAF)
        control_row: Control genotype counts [ctrl_0, ctrl_1, ctrl_2]
        n_cases: Number of cases
        epsilon: Privacy parameter
        confidence_level: Confidence level for CI
        trials: Number of simulation trials
        track_timing: Whether to track timing for this SNP

    Returns:
        (is_flagged: bool, within_ci: bool, ci_low: float, ci_high: float, elapsed_time: float)
    """
    global timing_results

    start_time = time.time()

    # Compute MAF from control (as we would in practice)
    maf = get_maf_from_row(control_row)
    if maf < 0.01:
        maf = 0.05  # Default for rare variants

    # Simulate chi2 distribution under DP
    _, high_conf, low_conf = simulate_chi2_with_confidence(
        n_cases, maf, epsilon, control_row,
        trials=trials, confidence_level=confidence_level
    )

    # Check if reported chi2 is within confidence interval
    within_ci = high_conf[0] <= reported_chi2 <= high_conf[1]

    # If outside CI, flag as needing further validation
    is_flagged = not within_ci

    elapsed_time = time.time() - start_time

    if track_timing:
        timing_results.add_snp_time(elapsed_time)

    return is_flagged, within_ci, high_conf[0], high_conf[1], elapsed_time


def run_provgen_detection_experiment(dataset, beta_values, error_type='reporting',
                                      epsilon=3, n_trials=5, max_snps=50, seed=42,
                                      track_flow=False):
    """
    Test PROVGEN's ability to detect errors in reported statistics.

    Error Types:
    - Reporting Error (beta_r): chi2_reported = chi2_true * Uniform(1-beta_r, 1+beta_r)
    - Deviation Error (beta_d): chi2_reported = chi2_true + N(0, beta_d)

    Paper Metrics:
    - Detection Accuracy = detected errors / total injected errors

    Args:
        dataset: DATASET enum value
        beta_values: List of beta values to test
        error_type: 'reporting' or 'deviation'
        epsilon: Privacy parameter
        n_trials: Number of trials per beta value
        max_snps: Maximum number of SNPs to test
        seed: Random seed
        track_flow: Whether to track decision flow

    Returns:
        dict: {beta: detection_rate}
    """
    global decision_flow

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
    snp_times = []

    for beta in beta_values:
        print(f"  Testing beta = {beta:.0e} (epsilon={epsilon})...")
        trial_rates = []

        for trial in range(n_trials):
            np.random.seed(seed + trial)
            detected = 0
            total_errors = 0

            for snp_info in significant_snps:
                true_chi2 = snp_info['true_chi2']
                control_row = snp_info['control_row']
                n_cases = snp_info['n_cases']

                # Inject error into REPORTED statistic
                if error_type == 'reporting':
                    multiplier = np.random.uniform(1 - beta, 1 + beta)
                    reported_chi2 = true_chi2 * multiplier
                else:
                    reported_chi2 = max(0.001, true_chi2 + np.random.normal(0, beta))

                total_errors += 1

                # Run PROVGEN validation with timing
                is_flagged, within_ci, ci_low, ci_high, elapsed = validate_single_snp_provgen(
                    reported_chi2=reported_chi2,
                    true_chi2=true_chi2,
                    control_row=control_row,
                    n_cases=n_cases,
                    epsilon=epsilon,
                    confidence_level=0.95,
                    trials=200  # Reduced for speed
                )

                snp_times.append(elapsed)

                # Track decision flow
                if track_flow:
                    if within_ci:
                        decision_flow.record_provgen_trusted()
                    else:
                        decision_flow.record_needs_regenov()
                        # In integrated pipeline, would run REGenOV here
                        # For now, we just flag as needing REGenOV
                        decision_flow.record_regenov_result(is_flagged)

                if is_flagged:
                    detected += 1

            if total_errors > 0:
                detection_rate = detected / total_errors
                trial_rates.append(detection_rate)

        results[beta] = np.mean(trial_rates) if trial_rates else 0.0
        print(f"    Detection accuracy: {results[beta]:.3f}")

    dataset_elapsed = time.time() - dataset_start
    timing_results.per_dataset_times[f"{dataset.name}_{error_type}"] = dataset_elapsed

    return results


def run_provgen_epsilon_comparison(dataset, beta_values, epsilon_values=[1, 3, 10],
                                    error_type='reporting', n_trials=3, max_snps=30, seed=42):
    """
    Compare PROVGEN detection across different epsilon values.

    Returns:
        dict: {epsilon: {beta: detection_rate}}
    """
    results = {}

    for epsilon in epsilon_values:
        print(f"\n  Testing epsilon = {epsilon}...")
        results[epsilon] = run_provgen_detection_experiment(
            dataset, beta_values, error_type=error_type,
            epsilon=epsilon, n_trials=n_trials, max_snps=max_snps, seed=seed
        )

    return results


# ============= FIGURE GENERATION =============

def generate_figure_6(results_by_dataset, output_dir='figures_provgen'):
    """
    Generate Figure 6: PROVGEN Detection Accuracy vs Error Level.
    Similar format to REGenOV Figure 3.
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
    plt.savefig(f'{output_dir}/fig6_provgen_detection_accuracy.png', bbox_inches='tight', dpi=300)
    plt.savefig(f'{output_dir}/fig6_provgen_detection_accuracy.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 6 to {output_dir}/")


def generate_figure_6_by_epsilon(results_by_epsilon, output_dir='figures_provgen'):
    """
    Generate Figure 6b: PROVGEN Detection Accuracy by Epsilon.
    Shows how different epsilon values affect detection.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # (a) Vs. Reporting Error
    ax = axes[0]
    for epsilon, results in sorted(results_by_epsilon.items()):
        betas = sorted(results.keys())
        rates = [results[b] for b in betas]
        ax.plot(betas, rates, marker=MARKERS[list(EPSILON_COLORS.keys()).index(epsilon) % len(MARKERS)],
                label=f'ε={epsilon}', color=EPSILON_COLORS.get(epsilon, 'gray'),
                linewidth=2, markersize=6)

    ax.set_xscale('log')
    ax.set_xlabel(r'$\beta_r$ (logscale)')
    ax.set_ylabel('Detection Accuracy')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(title='Privacy Budget', loc='lower right')
    ax.set_title('(a) Vs. Reporting Error')
    ax.grid(True, alpha=0.3)

    # (b) Placeholder or additional analysis
    ax = axes[1]
    ax.text(0.5, 0.5, 'Detection by Epsilon\n(Additional analysis)',
            transform=ax.transAxes, ha='center', va='center', fontsize=12)
    ax.set_xlabel(r'$\beta_d$ (logscale)')
    ax.set_ylabel('Detection Accuracy')
    ax.set_title('(b) Impact of Privacy Budget')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(output_dir).mkdir(exist_ok=True)
    plt.savefig(f'{output_dir}/fig6b_provgen_by_epsilon.png', bbox_inches='tight', dpi=300)
    plt.savefig(f'{output_dir}/fig6b_provgen_by_epsilon.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved Figure 6b to {output_dir}/")


def save_timing_results(output_dir='figures_timing'):
    """Save timing results to JSON file."""
    global timing_results, decision_flow

    Path(output_dir).mkdir(exist_ok=True)

    results = {
        'method': 'PROVGEN',
        'timing': timing_results.get_summary(),
        'decision_flow': decision_flow.get_summary()
    }

    output_path = f'{output_dir}/provgen_timing_results.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nTiming results saved to {output_path}")
    return results


def run_experiments_and_generate_figures(output_dir='figures_provgen'):
    """Run PROVGEN detection experiments and generate figures with real data."""
    global timing_results, decision_flow

    # Reset global trackers
    timing_results = TimingResults()
    decision_flow = DecisionFlowTracker()

    method_start = time.time()

    print("=" * 60)
    print("Generating PROVGEN Detection Accuracy Figures")
    print("Using REAL DATA (lactose, hair, eye datasets)")
    print("=" * 60)
    print("\nMethodology:")
    print("  - Error injection: Applied to REPORTED chi-square statistics")
    print("  - Detection: Chi2 outside confidence interval -> flagged")
    print("  - Uses randomized response DP mechanism")
    print("\nPaper Metrics:")
    print("  - Detection Accuracy = detected errors / total injected errors")
    print("  - Decision Flow: PROVGEN CI -> REGenOV -> Trusted/Flagged")
    print("=" * 60)

    beta_values = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

    # ===== Figure 6: PROVGEN Detection Accuracy =====
    print("\n--- Generating Figure 6 Data (PROVGEN Detection) ---")
    results_by_dataset = {}

    for dataset in [DATASET.lactose, DATASET.hair, DATASET.eye]:
        dataset_name = {
            'lactose': 'Lactose Intolerance',
            'hair': 'Hair Color',
            'eye': 'Eye Color'
        }.get(dataset.name, dataset.name)

        print(f"\nProcessing {dataset_name}...")

        try:
            # Reporting error (epsilon=3 as default)
            print("  Running reporting error experiment...")
            reporting_results = run_provgen_detection_experiment(
                dataset, beta_values, error_type='reporting',
                epsilon=3, n_trials=3, max_snps=50, track_flow=True
            )

            # Deviation error
            print("  Running deviation error experiment...")
            deviation_results = run_provgen_detection_experiment(
                dataset, beta_values, error_type='deviation',
                epsilon=3, n_trials=3, max_snps=50, track_flow=True
            )

            results_by_dataset[dataset_name] = {
                'reporting': reporting_results,
                'deviation': deviation_results
            }

            print(f"  {dataset_name} complete!")

        except FileNotFoundError as e:
            print(f"  Skipping {dataset_name}: {e}")
            continue

    if results_by_dataset:
        generate_figure_6(results_by_dataset, output_dir)

    # ===== Figure 6b: Epsilon Comparison =====
    print("\n--- Generating Figure 6b Data (Epsilon Comparison) ---")

    try:
        print("\nRunning epsilon comparison on Lactose dataset...")
        results_by_epsilon = run_provgen_epsilon_comparison(
            DATASET.lactose, beta_values, epsilon_values=[1, 3, 10],
            error_type='reporting', n_trials=2, max_snps=30
        )
        generate_figure_6_by_epsilon(results_by_epsilon, output_dir)

    except FileNotFoundError as e:
        print(f"  Skipping Figure 6b: {e}")

    # Record total method time
    total_elapsed = time.time() - method_start
    timing_results.per_method_times['PROVGEN_total'] = total_elapsed

    # Save timing and decision flow results
    timing_data = save_timing_results('figures_timing')

    print("\n" + "=" * 60)
    print("PROVGEN figure generation complete!")
    print(f"Figures saved to: {output_dir}/")
    print("\n--- Timing Summary ---")
    print(f"Total SNPs validated: {timing_data['timing']['total_snps_validated']}")
    print(f"Avg per-SNP time: {timing_data['timing']['avg_snp_time_sec']:.3f} sec")
    print(f"Total PROVGEN time: {total_elapsed:.1f} sec")
    print("\n--- Decision Flow Summary ---")
    flow = timing_data['decision_flow']
    print(f"Total SNPs: {flow['total_snps']}")
    print(f"Trusted by PROVGEN: {flow['trusted_by_provgen']} ({flow['provgen_pass_rate']*100:.1f}%)")
    print(f"Needs REGenOV: {flow['needs_regenov']}")
    print(f"Final flagged: {flow['flagged']} ({flow['final_flagged_rate']*100:.1f}%)")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Generate PROVGEN detection accuracy figures')
    parser.add_argument('--output', type=str, default='figures_provgen',
                        help='Output directory for figures')
    args = parser.parse_args()

    run_experiments_and_generate_figures(output_dir=args.output)
