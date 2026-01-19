"""
Time Complexity Benchmarks for PROVGEN and REGenOV.

PROVGEN Timing (Section 7.2.4):
- Benchmarks randomized response mechanism across SNP counts
- X-axis: Number of SNPs (25, 50, 100, 500, 1000, 2000, 5000, 10000)
- Y-axis: Execution time (seconds)

REGenOV Timing (Table 1):
- Benchmarks grid search across sample sizes
- Sample sizes: 100, 1000, 10000, 100000, 1000000
- Single SNP validation time at each sample size

Note: Only timing our methods (PROVGEN, REGenOV). Baseline methods
(DPSyn, PrivBayes, GAN) exist as pre-generated data only.

Usage:
    python benchmark_time_complexity.py
    python benchmark_time_complexity.py --quick  # Quick run with fewer trials
    python benchmark_time_complexity.py --provgen-only  # Only run PROVGEN benchmarks
    python benchmark_time_complexity.py --regenov-only  # Only run REGenOV benchmarks
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
from scipy.stats import chi2_contingency
from tqdm import tqdm
import time
import json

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

EPSILON_COLORS = {
    1: '#d62728',   # Red
    3: '#9467bd',   # Purple
    10: '#2ca02c',  # Green
}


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
    genotype_probs = [max(0.001, p) for p in genotype_probs]
    sampled_case_row = np.random.dirichlet(np.array(genotype_probs) * 10) * n_cases
    case_row = np.round(sampled_case_row).astype(int)
    diff = n_cases - sum(case_row)
    max_idx = np.argmax(case_row)
    case_row[max_idx] += diff
    return list(case_row)


def generate_synthetic_snp_data(n_samples, n_snps, maf_range=(0.05, 0.45)):
    """Generate synthetic genotype data for benchmarking."""
    data = np.zeros((n_samples, n_snps), dtype=int)

    for snp in range(n_snps):
        maf = np.random.uniform(*maf_range)
        genotype_probs = estimate_snp_distribution(maf)

        for i in range(n_samples):
            data[i, snp] = np.random.choice([0, 1, 2], p=genotype_probs)

    return data


# ============= PROVGEN TIMING FUNCTIONS =============

def randomized_response_single(snp_values, epsilon):
    """Apply randomized response to SNP values for differential privacy."""
    p = np.exp(epsilon) / (np.exp(epsilon) + 2)
    noisy_snp = np.array([
        val if np.random.random() < p else np.random.choice([0, 1, 2])
        for val in snp_values
    ])
    return noisy_snp


def randomized_response_vectorized(data, epsilon):
    """Vectorized randomized response for entire dataset."""
    p = np.exp(epsilon) / (np.exp(epsilon) + 2)
    n_samples, n_snps = data.shape

    # Generate masks for which values to keep vs randomize
    keep_mask = np.random.random((n_samples, n_snps)) < p

    # Generate random replacements
    random_values = np.random.choice([0, 1, 2], size=(n_samples, n_snps))

    # Apply randomized response
    noisy_data = np.where(keep_mask, data, random_values)

    return noisy_data


def provgen_process_dataset(case_data, control_data, epsilon):
    """
    Full PROVGEN processing pipeline.

    Steps:
    1. Apply randomized response to case data
    2. Compute chi-square statistics for all SNPs
    3. Return noisy data and statistics
    """
    # Step 1: Apply randomized response
    noisy_case_data = randomized_response_vectorized(case_data, epsilon)

    # Step 2: Compute chi-square for all SNPs
    n_snps = case_data.shape[1]
    chi2_stats = np.zeros(n_snps)
    p_values = np.zeros(n_snps)

    for snp_idx in range(n_snps):
        case_row = get_genotype_counts(noisy_case_data[:, snp_idx])
        control_row = get_genotype_counts(control_data[:, snp_idx])
        chi2_stats[snp_idx], p_values[snp_idx] = compute_chi2_stat(case_row, control_row)

    return noisy_case_data, chi2_stats, p_values


def benchmark_provgen_time(n_snps_list, epsilon_values=[1, 3, 10],
                           n_samples=1000, n_trials=10, seed=42):
    """
    Benchmark PROVGEN randomized response across SNP counts.

    Args:
        n_snps_list: List of SNP counts to test (e.g., [25, 50, 100, ...])
        epsilon_values: Privacy parameters to test
        n_samples: Number of samples (fixed)
        n_trials: Number of timing trials per configuration
        seed: Random seed

    Returns:
        DataFrame with columns: n_snps, epsilon, trial, time_seconds
    """
    results = []
    np.random.seed(seed)

    print("=" * 60)
    print("PROVGEN Time Complexity Benchmark")
    print("=" * 60)
    print(f"SNP counts: {n_snps_list}")
    print(f"Epsilon values: {epsilon_values}")
    print(f"Samples: {n_samples}, Trials: {n_trials}")
    print("=" * 60)

    for n_snps in tqdm(n_snps_list, desc="SNP counts"):
        # Generate synthetic data once per SNP count
        case_data = generate_synthetic_snp_data(n_samples, n_snps)
        control_data = generate_synthetic_snp_data(n_samples, n_snps)

        for epsilon in epsilon_values:
            for trial in range(n_trials):
                # Time the PROVGEN process
                start_time = time.perf_counter()
                _, _, _ = provgen_process_dataset(case_data, control_data, epsilon)
                end_time = time.perf_counter()

                results.append({
                    'n_snps': n_snps,
                    'epsilon': epsilon,
                    'trial': trial,
                    'time_seconds': end_time - start_time
                })

    df = pd.DataFrame(results)
    return df


# ============= REGenOV TIMING FUNCTIONS =============

# Global list for grid search results
exact_matches = []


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


def grid_search_rectangle(x1, y1, x2, y2, n_case, control_row, target_value,
                          tol=1e-6, find_all=False, pseudocount=0.5):
    """Grid search within a rectangle to find case rows matching target chi2."""
    global exact_matches

    if (not find_all) and exact_matches:
        return

    x1, x2 = max(0, int(x1)), min(n_case, int(x2))
    y1, y2 = max(0, int(y1)), min(n_case, int(y2))

    for case_0 in range(x1, x2 + 1):
        for case_1 in range(y1, y2 + 1):
            case_2 = n_case - case_0 - case_1
            if case_2 < 0 or case_2 > n_case:
                continue

            case_row = (case_0, case_1, case_2)
            stat_value = calc_chi2_for_case(case_row, control_row, pseudocount)

            if abs(stat_value - target_value) < tol:
                exact_matches.append((case_row, stat_value))
                if not find_all:
                    return


def recursive_search(x1, y1, x2, y2, n_case, control_row, target_value,
                     tol=1e-6, find_all=False, pseudocount=0.5, t=5):
    """Recursively divide and search rectangles for matching case rows."""
    global exact_matches

    if (not find_all) and exact_matches:
        return

    if (x2 - x1) <= t and (y2 - y1) <= t:
        grid_search_rectangle(x1, y1, x2, y2, n_case, control_row, target_value,
                             tol, find_all, pseudocount)
        return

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
                           tol, find_all, pseudocount, t)


def mc_find_outer_points(n_samples, x_range, y_range, n_case, control_row,
                          target_value, d, pseudocount=0.5):
    """Monte Carlo sampling to find points near the target value."""
    outer_points = []

    for _ in range(n_samples):
        case_0 = np.random.randint(x_range[0], x_range[1] + 1)
        case_1 = np.random.randint(y_range[0], y_range[1] + 1)
        case_2 = n_case - case_0 - case_1

        if case_2 < 0 or case_2 > n_case:
            continue

        case_row = (case_0, case_1, case_2)
        stat_value = calc_chi2_for_case(case_row, control_row, pseudocount)

        if abs(stat_value - target_value) <= d:
            outer_points.append((case_0, case_1))

    return outer_points


def find_target_region_and_search(n_mc_samples, n_case, control_row, target_value,
                                   d=5, t=5, tol=1e-6, find_all=False):
    """Main REGenOV function: find case rows that produce the target statistic."""
    global exact_matches
    exact_matches.clear()

    # Step 1: Monte Carlo sampling to find bounding region
    outer_points = mc_find_outer_points(
        n_mc_samples, (0, n_case), (0, n_case),
        n_case, control_row, target_value, d
    )

    if not outer_points:
        outer_points = mc_find_outer_points(
            n_mc_samples * 2, (0, n_case), (0, n_case),
            n_case, control_row, target_value, d * 3
        )

    if not outer_points:
        outer_points = mc_find_outer_points(
            n_mc_samples * 3, (0, n_case), (0, n_case),
            n_case, control_row, target_value, d * 10
        )

    if not outer_points:
        recursive_search(0, 0, n_case, n_case, n_case, control_row, target_value,
                        tol, find_all, 0.5, t)
        return

    # Step 2: Compute bounding box from outer points
    xs = [p[0] for p in outer_points]
    ys = [p[1] for p in outer_points]
    margin = max(10, (max(xs) - min(xs)) // 2, (max(ys) - min(ys)) // 2)
    min_x, max_x = max(0, min(xs) - margin), min(n_case, max(xs) + margin)
    min_y, max_y = max(0, min(ys) - margin), min(n_case, max(ys) + margin)

    # Step 3: Recursive search within bounding box
    recursive_search(min_x, min_y, max_x, max_y, n_case, control_row, target_value,
                    tol, find_all, 0.5, t)


def regenov_validate_single_snp(target_chi2, control_row, n_cases,
                                 decimal_digits=6, find_all=True):
    """
    Run REGenOV validation on a single SNP.

    Returns the time taken for the grid search.
    """
    global exact_matches

    tol = 10 ** -(decimal_digits - 1) * 0.5
    target_value = round(target_chi2, decimal_digits)

    find_target_region_and_search(
        n_mc_samples=max(1000, n_cases * 10),
        n_case=n_cases,
        control_row=control_row,
        target_value=target_value,
        d=max(5, target_chi2 * 0.1),
        t=5,
        tol=tol,
        find_all=find_all
    )

    return len(exact_matches)


def benchmark_regenov_scalability(n_samples_list, n_trials=10, seed=42):
    """
    Benchmark REGenOV grid search across sample sizes.

    This replicates Table 1 from the REGenOV paper:
    | # Case Samples | Time (seconds) |
    |----------------|----------------|
    | 100            | 0.57           |
    | 1,000          | 6.83           |
    | 10,000         | 171.22         |
    | 100,000        | 1,348.39       |
    | 1,000,000      | 7,565.78       |

    Args:
        n_samples_list: List of sample sizes to test
        n_trials: Number of timing trials per sample size
        seed: Random seed

    Returns:
        DataFrame with columns: n_samples, trial, time_seconds
    """
    results = []
    np.random.seed(seed)

    print("=" * 60)
    print("REGenOV Time Complexity Benchmark (Table 1 Replication)")
    print("=" * 60)
    print(f"Sample sizes: {n_samples_list}")
    print(f"Trials: {n_trials}")
    print("=" * 60)

    for n_samples in tqdm(n_samples_list, desc="Sample sizes"):
        # Generate synthetic control row (fixed for consistency)
        maf = 0.3  # Typical MAF
        control_row = synthesize_case_row_from_maf(maf, n_samples)

        # Generate a realistic target chi2
        case_row = synthesize_case_row_from_maf(maf * 1.1, n_samples)  # Slightly different MAF
        target_chi2, _ = compute_chi2_stat(case_row, control_row)

        for trial in range(n_trials):
            # Time the REGenOV validation
            start_time = time.perf_counter()
            n_matches = regenov_validate_single_snp(
                target_chi2=target_chi2,
                control_row=control_row,
                n_cases=n_samples,
                decimal_digits=6,
                find_all=True
            )
            end_time = time.perf_counter()

            results.append({
                'n_samples': n_samples,
                'trial': trial,
                'time_seconds': end_time - start_time,
                'n_matches': n_matches
            })

            # Print progress for large sample sizes
            if n_samples >= 10000:
                print(f"  n_samples={n_samples}, trial={trial}, "
                      f"time={end_time - start_time:.2f}s, matches={n_matches}")

    df = pd.DataFrame(results)
    return df


# ============= FIGURE GENERATION =============

def generate_provgen_timing_figure(df, output_dir='figures_timing'):
    """Generate PROVGEN timing figure: Time vs SNP count."""
    Path(output_dir).mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    for epsilon in df['epsilon'].unique():
        subset = df[df['epsilon'] == epsilon]
        means = subset.groupby('n_snps')['time_seconds'].mean()
        stds = subset.groupby('n_snps')['time_seconds'].std()

        ax.errorbar(means.index, means.values, yerr=stds.values,
                    marker='o', label=f'ε={epsilon}',
                    color=EPSILON_COLORS.get(epsilon, 'gray'),
                    linewidth=2, markersize=6, capsize=3)

    ax.set_xlabel('Number of SNPs')
    ax.set_ylabel('Execution Time (seconds)')
    ax.set_title('PROVGEN Randomized Response Time Complexity')
    ax.legend(title='Privacy Budget')
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/provgen_timing.png', bbox_inches='tight', dpi=300)
    plt.savefig(f'{output_dir}/provgen_timing.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved PROVGEN timing figure to {output_dir}/")


def generate_regenov_timing_table(df, output_dir='figures_timing'):
    """Generate REGenOV timing table matching Table 1 from paper."""
    Path(output_dir).mkdir(exist_ok=True)

    # Compute summary statistics
    summary = df.groupby('n_samples').agg({
        'time_seconds': ['mean', 'std', 'min', 'max']
    }).round(2)
    summary.columns = ['mean_time', 'std_time', 'min_time', 'max_time']

    # Format as markdown table
    table_lines = [
        "# REGenOV Time Complexity (Table 1 Replication)",
        "",
        "| # Case Samples | Time (seconds) | Std Dev |",
        "|----------------|----------------|---------|"
    ]

    for n_samples, row in summary.iterrows():
        table_lines.append(
            f"| {n_samples:,} | {row['mean_time']:.2f} | {row['std_time']:.2f} |"
        )

    table_lines.extend([
        "",
        "## Reference (from paper):",
        "| # Case Samples | Time (seconds) |",
        "|----------------|----------------|",
        "| 100 | 0.57 |",
        "| 1,000 | 6.83 |",
        "| 10,000 | 171.22 |",
        "| 100,000 | 1,348.39 |",
        "| 1,000,000 | 7,565.78 |"
    ])

    with open(f'{output_dir}/regenov_timing_table.md', 'w') as f:
        f.write('\n'.join(table_lines))

    print(f"Saved REGenOV timing table to {output_dir}/regenov_timing_table.md")

    # Also generate a figure
    fig, ax = plt.subplots(figsize=(8, 5))

    means = summary['mean_time']
    stds = summary['std_time']

    ax.errorbar(means.index, means.values, yerr=stds.values,
                marker='o', color='#1f77b4', linewidth=2, markersize=8, capsize=3)

    ax.set_xlabel('Number of Case Samples')
    ax.set_ylabel('Execution Time (seconds)')
    ax.set_title('REGenOV Grid Search Time Complexity')
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/regenov_timing.png', bbox_inches='tight', dpi=300)
    plt.savefig(f'{output_dir}/regenov_timing.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved REGenOV timing figure to {output_dir}/")

    return summary


def run_all_benchmarks(output_dir='figures_timing', quick=False,
                       provgen_only=False, regenov_only=False):
    """Run all timing benchmarks and generate outputs."""

    Path(output_dir).mkdir(exist_ok=True)

    # Configuration
    if quick:
        provgen_snps = [25, 100, 500, 1000]
        regenov_samples = [100, 1000]
        n_trials = 3
    else:
        provgen_snps = [25, 50, 100, 500, 1000, 2000, 5000, 10000]
        regenov_samples = [100, 1000, 10000]  # Skip very large for practical runtime
        n_trials = 10

    # PROVGEN Benchmarks
    if not regenov_only:
        print("\n" + "=" * 60)
        print("Running PROVGEN Timing Benchmarks")
        print("=" * 60)

        provgen_df = benchmark_provgen_time(
            n_snps_list=provgen_snps,
            epsilon_values=[1, 3, 10],
            n_samples=1000,
            n_trials=n_trials
        )

        # Save results
        provgen_df.to_csv(f'{output_dir}/provgen_timing.csv', index=False)
        print(f"Saved PROVGEN timing data to {output_dir}/provgen_timing.csv")

        # Generate figure
        generate_provgen_timing_figure(provgen_df, output_dir)

        # Print summary
        print("\nPROVGEN Timing Summary:")
        print(provgen_df.groupby(['n_snps', 'epsilon'])['time_seconds'].mean().unstack())

    # REGenOV Benchmarks
    if not provgen_only:
        print("\n" + "=" * 60)
        print("Running REGenOV Timing Benchmarks")
        print("=" * 60)

        regenov_df = benchmark_regenov_scalability(
            n_samples_list=regenov_samples,
            n_trials=n_trials
        )

        # Save results
        regenov_df.to_csv(f'{output_dir}/regenov_timing.csv', index=False)
        print(f"Saved REGenOV timing data to {output_dir}/regenov_timing.csv")

        # Generate table and figure
        summary = generate_regenov_timing_table(regenov_df, output_dir)

        # Print summary
        print("\nREGenOV Timing Summary:")
        print(summary)

    print("\n" + "=" * 60)
    print("Benchmarking complete!")
    print(f"Results saved to: {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Run time complexity benchmarks')
    parser.add_argument('--quick', action='store_true',
                        help='Quick run with fewer configurations')
    parser.add_argument('--provgen-only', action='store_true',
                        help='Only run PROVGEN benchmarks')
    parser.add_argument('--regenov-only', action='store_true',
                        help='Only run REGenOV benchmarks')
    parser.add_argument('--output', type=str, default='figures_timing',
                        help='Output directory for results')
    args = parser.parse_args()

    run_all_benchmarks(
        output_dir=args.output,
        quick=args.quick,
        provgen_only=args.provgen_only,
        regenov_only=args.regenov_only
    )
