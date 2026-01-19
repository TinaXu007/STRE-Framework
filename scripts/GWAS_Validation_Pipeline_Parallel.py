"""
GWAS Validation Pipeline - Parallelized Version
Uses multiprocessing to utilize all CPU cores for Monte Carlo simulations.

Speed improvements:
- Multiprocessing for SNP classification (uses all CPU cores)
- Default 1000 trials for statistical accuracy (configurable)
- Vectorized operations where possible
"""

import numpy as np
from collections import Counter
from tqdm import tqdm
from scipy.stats import chi2_contingency, norm, chi2 as chi2_dist
import multiprocessing as mp
from functools import partial
import os

# Get number of CPU cores
N_CORES = mp.cpu_count()
print(f"[Parallel Pipeline] Detected {N_CORES} CPU cores")

# ============= HELPER FUNCTIONS (same as original) =============

def get_maf(case_row):
    """Compute Minor Allele Frequency (MAF) given a SNP case row."""
    total_alleles = sum(case_row) * 2
    if total_alleles == 0:
        return 0.0
    maf = (case_row[2] * 2 + case_row[1]) / total_alleles
    return maf


def get_maf_from_data(snp_column):
    """Compute MAF from raw SNP data column."""
    counts = Counter(snp_column)
    case_row = [counts.get(0, 0), counts.get(1, 0), counts.get(2, 0)]
    return get_maf(case_row)


def compute_chi2_stat(case_row, control_row, pseudocount=0.5):
    """Compute chi-square statistic for a contingency table with Cases first."""
    table = np.array([case_row, control_row])
    zero_columns = np.where((table[0] == 0) & (table[1] == 0))[0]
    if len(zero_columns) > 0:
        table = table + pseudocount
    chi2, p_value, _, _ = chi2_contingency(table, correction=False)
    return chi2, p_value


def compute_chi2_stat_from_data(case_data, control_data):
    """Compute chi2 stat from raw SNP data columns."""
    case_counts = Counter(case_data)
    control_counts = Counter(control_data)
    case_row = [case_counts.get(0, 0), case_counts.get(1, 0), case_counts.get(2, 0)]
    control_row = [control_counts.get(0, 0), control_counts.get(1, 0), control_counts.get(2, 0)]
    chi2, _ = compute_chi2_stat(case_row, control_row)
    return chi2


def get_genotype_counts(snp_column):
    """Get genotype counts [count_0, count_1, count_2] from SNP column."""
    counts = Counter(snp_column)
    return [counts.get(0, 0), counts.get(1, 0), counts.get(2, 0)]


def calc_chi_pvalues(case_data, control_data):
    """Calculate chi-square p-values for all SNPs."""
    n_snps = case_data.shape[1]
    p_values = np.zeros(n_snps)

    for i in range(n_snps):
        case_row = [0, 0, 0]
        control_row = [0, 0, 0]

        for val, count in Counter(case_data[:, i]).items():
            if 0 <= val <= 2:
                case_row[int(val)] = count
        for val, count in Counter(control_data[:, i]).items():
            if 0 <= val <= 2:
                control_row[int(val)] = count

        _, p_values[i] = compute_chi2_stat(case_row, control_row)

    return p_values


def estimate_snp_distribution(maf):
    """Estimate genotype distribution based on MAF using Hardy-Weinberg Equilibrium."""
    p = maf
    q = 1 - p
    genotype_probs = [q**2, 2*p*q, p**2]
    return genotype_probs


def synthesize_case_row_from_maf(maf, n_cases):
    """Generate a case row using Dirichlet sampling based on estimated SNP genotype distribution."""
    genotype_probs = estimate_snp_distribution(maf)
    # Add small pseudocount to avoid alpha=0 for Dirichlet (requires all alpha > 0)
    alpha = np.array(genotype_probs) * 10 + 0.01
    sampled_case_row = np.random.dirichlet(alpha) * n_cases
    case_row = np.round(sampled_case_row).astype(int)
    diff = n_cases - sum(case_row)
    max_idx = np.argmax(case_row)
    case_row[max_idx] += diff
    return case_row


def apply_randomized_response_to_cases(case_row, epsilon):
    """Expand case row and apply randomized response to each SNP value."""
    p = np.exp(epsilon) / (np.exp(epsilon) + 2)
    expanded_cases = []
    for i, count in enumerate(case_row):
        expanded_cases.extend([i] * count)

    # Vectorized randomized response
    n = len(expanded_cases)
    probs = np.random.random(n)
    noisy_cases = np.where(probs < p, expanded_cases,
                           np.random.choice([0, 1, 2], n))

    unique, counts = np.unique(noisy_cases, return_counts=True)
    noisy_case_row = np.zeros(3, dtype=int)
    for u, c in zip(unique, counts):
        noisy_case_row[int(u)] = c
    return noisy_case_row


def generate_chi2_under_rr(case_row, epsilon, control_row):
    """Generate a single chi-square statistic with randomized response applied to cases."""
    noisy_case_row = apply_randomized_response_to_cases(case_row, epsilon)
    chi2_stat, _ = compute_chi2_stat(list(noisy_case_row), control_row)
    return chi2_stat


def simulate_chi2_with_confidence(n_cases, maf, epsilon, control_row, trials=1000, confidence_level=0.95):
    """Run chi-square simulations with randomized response and compute confidence intervals."""
    chi2_stats = []
    for _ in range(trials):
        case_row = synthesize_case_row_from_maf(maf, n_cases)
        chi2_stat = generate_chi2_under_rr(case_row, epsilon, control_row)
        chi2_stats.append(chi2_stat)

    mean_chi2 = np.mean(chi2_stats)
    std_chi2 = np.std(chi2_stats)
    z_score = norm.ppf(confidence_level)
    high_confidence_range = (max(0, mean_chi2 - z_score * std_chi2), mean_chi2 + z_score * std_chi2)
    low_confidence_range = (max(0, mean_chi2 - 3 * std_chi2), mean_chi2 + 3 * std_chi2)
    return chi2_stats, high_confidence_range, low_confidence_range


# ============= PARALLELIZED FUNCTIONS =============

def classify_single_snp(args):
    """
    Classify a single SNP - designed for multiprocessing.

    Args:
        args: tuple of (snp_id, observed_chi2, control_row, n_cases, is_dp_significant,
                       epsilon, trials, confidence_level, large_drift)

    Returns:
        tuple: (snp_id, classification)
    """
    (snp_id, observed_chi2, control_row, n_cases, is_dp_significant,
     epsilon, trials, confidence_level, large_drift) = args

    # If large drift, immediately flag
    if large_drift:
        return (snp_id, 'FLAGGED')

    # If not significant in DP GWAS, go to REGenOV
    if not is_dp_significant:
        return (snp_id, 'REGENOV_NEEDED')

    # Get confidence intervals via simulation
    maf = get_maf(list(control_row))
    _, high_conf, low_conf = simulate_chi2_with_confidence(
        n_cases, maf, epsilon, control_row,
        trials=trials, confidence_level=confidence_level
    )

    # Check if within confidence interval
    if high_conf[0] <= observed_chi2 <= high_conf[1]:
        return (snp_id, 'PROVGEN_TRUSTED')
    else:
        return (snp_id, 'REGENOV_NEEDED')


def check_retention_rate(original_significant, dp_significant, expected_retention,
                         tolerance_factor=0.5):
    """Check if actual retention is significantly below expected retention."""
    if len(original_significant) == 0:
        return False, 1.0

    retained = original_significant.intersection(dp_significant)
    actual_retention = len(retained) / len(original_significant)

    threshold = expected_retention * tolerance_factor
    is_large_drift = actual_retention < threshold

    return is_large_drift, actual_retention


def simulate_expected_retention(n_snps, n_cases, epsilon, control_rows, alpha=0.05,
                                  trials=50, confidence_level=0.95):
    """Simulate expected retention rate for given epsilon via Monte Carlo."""
    retention_rates = []

    for _ in range(trials):
        original_sig = 0
        retained = 0

        for snp_id, control_row in control_rows.items():
            maf = get_maf(list(control_row))
            case_row = synthesize_case_row_from_maf(maf, n_cases)

            orig_chi2, _ = compute_chi2_stat(list(case_row), list(control_row))
            orig_p = 1 - chi2_dist.cdf(orig_chi2, df=2)

            if orig_p < alpha:
                original_sig += 1
                dp_case_row = apply_randomized_response_to_cases(list(case_row), epsilon)
                dp_chi2, _ = compute_chi2_stat(list(dp_case_row), list(control_row))
                dp_p = 1 - chi2_dist.cdf(dp_chi2, df=2)

                if dp_p < alpha:
                    retained += 1

        if original_sig > 0:
            retention_rates.append(retained / original_sig)

    if len(retention_rates) == 0:
        return 0.5, 0.1, 0.25

    mean_ret = np.mean(retention_rates)
    std_ret = np.std(retention_rates)
    z = norm.ppf(confidence_level)
    lower_bound = max(0, mean_ret - z * std_ret)

    return mean_ret, std_ret, lower_bound


def evaluate_snps_parallel(original_snps, dp_snps, control_rows, epsilon, n_cases_per_snp,
                           expected_retention, alpha=0.05, trials=1000, confidence_level=0.95,
                           retention_tolerance=0.5, n_workers=None):
    """
    Evaluate SNPs using parallel processing.

    Args:
        n_workers: Number of worker processes (default: number of CPU cores)
    """
    if n_workers is None:
        n_workers = N_CORES

    results = {'PROVGEN_TRUSTED': [], 'REGENOV_NEEDED': [], 'FLAGGED': []}

    # Step 1: Check retention rate
    original_sig_set = set(original_snps.keys())
    dp_sig_set = {sid for sid, (_, pval) in dp_snps.items() if pval < alpha}
    large_drift, actual_retention = check_retention_rate(
        original_sig_set, dp_sig_set, expected_retention, retention_tolerance
    )
    print(f"  Expected retention: {expected_retention:.2%}")
    print(f"  Actual retention: {actual_retention:.2%}")
    print(f"  Large drift (error in reported stats): {large_drift}")

    # Prepare arguments for parallel processing
    snp_args = []
    for snp_id, (observed_chi2, p_value) in original_snps.items():
        control_row = control_rows[snp_id]
        n_cases = n_cases_per_snp[snp_id]
        is_dp_significant = snp_id in dp_sig_set

        snp_args.append((
            snp_id, observed_chi2, control_row, n_cases, is_dp_significant,
            epsilon, trials, confidence_level, large_drift
        ))

    # Run parallel classification
    print(f"  Using {n_workers} CPU cores for parallel processing...")

    with mp.Pool(processes=n_workers) as pool:
        # Use imap with tqdm for progress bar
        classifications = list(tqdm(
            pool.imap(classify_single_snp, snp_args),
            total=len(snp_args),
            desc="Classifying SNPs"
        ))

    # Collect results
    for snp_id, classification in classifications:
        results[classification].append(snp_id)

    return results


def run_regenov_validation(snp_ids, reported_chi2, reported_maf,
                           control_rows, n_cases_per_snp,
                           gwas_method_type='chi2', decimal_digits=6,
                           maf_threshold=0.05):
    """Run REGenOV validation (same as original)."""
    try:
        from Reverse_Engineering_Approach import (
            find_target_region_and_search, get_best_guess, exact_matches,
            get_maf_from_row, round_float
        )
        has_regenov = True
    except ImportError:
        has_regenov = False
        print("Warning: REGenOV module not available. Marking SNPs as needing manual validation.")

    results = {}
    tol = 10 ** -decimal_digits

    for snp_id in tqdm(snp_ids, desc="REGenOV Validation"):
        control_row = control_rows[snp_id]
        n_case = n_cases_per_snp[snp_id]
        target_chi2 = reported_chi2[snp_id]
        target_maf = reported_maf[snp_id]

        if has_regenov:
            exact_matches.clear()
            find_target_region_and_search(
                n_mc_samples=max(1000, n_case),
                n_case=n_case,
                control_row=control_row,
                target_value=round_float(target_chi2, decimal_digits),
                gwas_method_type=gwas_method_type,
                d=max(5, target_chi2 * 0.1),
                t=5,
                tol=tol,
                find_all=True,
                debug=False
            )

            if exact_matches:
                delta_maf, best_guess = get_best_guess(exact_matches, target_maf)
                reconstructed_maf = get_maf_from_row(best_guess)

                if delta_maf <= maf_threshold:
                    label = 'TRUSTED'
                else:
                    label = 'FLAGGED'

                results[snp_id] = {
                    'label': label,
                    'delta_maf': delta_maf,
                    'reconstructed_maf': reconstructed_maf,
                    'best_guess': best_guess
                }
            else:
                results[snp_id] = {
                    'label': 'FLAGGED',
                    'delta_maf': None,
                    'reconstructed_maf': None,
                    'best_guess': None,
                    'note': 'No matching case row found'
                }
        else:
            results[snp_id] = {
                'label': 'FLAGGED',
                'delta_maf': None,
                'reconstructed_maf': None,
                'best_guess': None,
                'note': 'REGenOV module not available'
            }

    return results


def run_full_validation_pipeline(target_data, reference_data, shared_data,
                                  epsilon, reported_maf=None,
                                  gwas_method='chi2', alpha=0.05,
                                  confidence_level=0.95,
                                  retention_threshold=0.5,
                                  maf_threshold=0.05,
                                  trials=1000,
                                  n_workers=None):
    """
    Run the complete GWAS validation pipeline with PARALLEL processing.

    Args:
        trials: Number of Monte Carlo trials per SNP (default: 200, reduce for speed)
        n_workers: Number of CPU cores to use (default: all available)
    """
    print("=" * 50)
    print("GWAS Validation Pipeline (PARALLEL)")
    print(f"Using {n_workers or N_CORES} CPU cores")
    print("=" * 50)

    # Step 1: Compute GWAS on both original and DP data
    print("\nStep 1: Running GWAS...")
    original_p_values = calc_chi_pvalues(target_data, reference_data)
    dp_p_values = calc_chi_pvalues(shared_data, reference_data)

    original_snps = {}
    dp_snps = {}
    control_rows = {}
    n_cases_per_snp = {}

    for idx in np.where(original_p_values < alpha)[0]:
        snp_id = str(idx)
        chi2 = compute_chi2_stat_from_data(target_data[:, idx], reference_data[:, idx])
        original_snps[snp_id] = (chi2, original_p_values[idx])
        control_rows[snp_id] = get_genotype_counts(reference_data[:, idx])
        n_cases_per_snp[snp_id] = target_data.shape[0]

    for idx in range(dp_p_values.shape[0]):
        snp_id = str(idx)
        chi2 = compute_chi2_stat_from_data(shared_data[:, idx], reference_data[:, idx])
        dp_snps[snp_id] = (chi2, dp_p_values[idx])

    print(f"  Original significant SNPs: {len(original_snps)}")

    # Step 1.5: Simulate expected retention rate
    print("\nStep 1.5: Simulating expected retention rate...")
    n_cases = target_data.shape[0]
    mean_ret, std_ret, lower_bound = simulate_expected_retention(
        len(control_rows), n_cases, epsilon, control_rows,
        alpha=alpha, trials=30, confidence_level=confidence_level
    )
    print(f"  Expected retention: {mean_ret:.2%} +/- {std_ret:.2%}")

    # Step 2-3: Classify SNPs (PARALLEL)
    print("\nStep 2-3: Classifying SNPs (PARALLEL)...")
    classification = evaluate_snps_parallel(
        original_snps, dp_snps, control_rows, epsilon, n_cases_per_snp,
        expected_retention=mean_ret,
        alpha=alpha, trials=trials, confidence_level=confidence_level,
        retention_tolerance=retention_threshold,
        n_workers=n_workers
    )

    print(f"  PROVGEN_TRUSTED: {len(classification['PROVGEN_TRUSTED'])}")
    print(f"  REGENOV_NEEDED: {len(classification['REGENOV_NEEDED'])}")
    print(f"  FLAGGED (error in reported stats): {len(classification['FLAGGED'])}")

    # Step 4: REGenOV validation
    regenov_results = {}
    regenov_snps = classification['REGENOV_NEEDED']

    if regenov_snps:
        print(f"\nStep 4: Running REGenOV on {len(regenov_snps)} SNPs...")
        reported_chi2 = {sid: original_snps[sid][0] for sid in regenov_snps}

        if reported_maf is None:
            reported_maf_subset = {sid: get_maf_from_data(target_data[:, int(sid)])
                                   for sid in regenov_snps}
        else:
            reported_maf_subset = {sid: reported_maf.get(sid, get_maf_from_data(target_data[:, int(sid)]))
                                   for sid in regenov_snps}

        regenov_results = run_regenov_validation(
            regenov_snps, reported_chi2, reported_maf_subset,
            control_rows, n_cases_per_snp,
            gwas_method_type=gwas_method,
            maf_threshold=maf_threshold
        )

    regenov_trusted = sum(1 for r in regenov_results.values() if r['label'] == 'TRUSTED')
    regenov_flagged = sum(1 for r in regenov_results.values() if r['label'] == 'FLAGGED')
    total_flagged = len(classification['FLAGGED']) + regenov_flagged

    summary = {
        'total_significant': len(original_snps),
        'provgen_trusted': len(classification['PROVGEN_TRUSTED']),
        'regenov_trusted': regenov_trusted,
        'flagged_large_drift': len(classification['FLAGGED']),
        'flagged_regenov': regenov_flagged,
        'total_flagged': total_flagged
    }

    print("\n" + "=" * 50)
    print("=== Validation Summary ===")
    print(f"Total significant SNPs: {summary['total_significant']}")
    print(f"PROVGEN Trusted: {summary['provgen_trusted']}")
    print(f"REGenOV Trusted: {summary['regenov_trusted']}")
    print(f"FLAGGED - Error in reported stats: {summary['flagged_large_drift']}")
    print(f"FLAGGED - REGenOV failed: {summary['flagged_regenov']}")
    print(f"TOTAL FLAGGED: {summary['total_flagged']}")
    print("=" * 50)

    return {
        'classification': classification,
        'regenov_results': regenov_results,
        'summary': summary
    }


if __name__ == "__main__":
    print("GWAS Validation Pipeline (Parallelized Version)")
    print("=" * 50)
    print(f"\nDetected {N_CORES} CPU cores")
    print("\nUsage: from GWAS_Validation_Pipeline_Parallel import run_full_validation_pipeline")
    print("\nSpeed improvements:")
    print("  - Uses all CPU cores for SNP classification")
    print("  - 1000 trials for statistical accuracy (matching REGenOV paper)")
    print("  - Expected ~10-12x speedup on multi-core systems")
