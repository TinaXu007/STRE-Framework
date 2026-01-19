"""
GWAS Validation Pipeline
Chains: PROVGEN → Cut-Off Estimation → REGenOV

Revised Decision Logic:
1. Check retention rate (actual vs expected for given epsilon)
2. If large drift → FLAGGED (error in reported statistics)
3. If SNP significant in DP GWAS and within confidence interval → PROVGEN_TRUSTED
4. Otherwise → REGenOV validation (compare ΔMAF)

Final Labels: TRUSTED or FLAGGED
"""

import numpy as np
from collections import Counter
from tqdm import tqdm
from scipy.stats import chi2_contingency, norm, chi2 as chi2_dist

# ============= IMPORTS FROM EXISTING NOTEBOOKS =============
# These will be imported from the respective notebooks/modules

# From Data Sharing Approach (PROVGEN)
# - calc_chi_pvalues, calc_or_pvalues
# - get_significant_snps

# From Cut-Off Estimation
# - simulate_chi2_with_confidence
# - evaluate_snps

# From Reverse Engineering Approach (REGenOV)
# - find_target_region_and_search
# - get_best_guess
# - exact_matches (global)
# - get_maf_from_row

# ============= HELPER FUNCTIONS =============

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
    sampled_case_row = np.random.dirichlet(np.array(genotype_probs) * 10) * n_cases
    case_row = np.round(sampled_case_row).astype(int)
    diff = n_cases - sum(case_row)
    max_idx = np.argmax(case_row)
    case_row[max_idx] += diff
    return case_row


def randomized_response(snp_values, epsilon):
    """Apply randomized response to SNP values for differential privacy."""
    p = np.exp(epsilon) / (np.exp(epsilon) + 2)
    noisy_snp = np.array([np.random.choice([0, 1, 2], p=[p, (1-p)/2, (1-p)/2]) for _ in snp_values])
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
    return noisy_case_row


def generate_chi2_under_rr(case_row, epsilon, control_row):
    """Generate a single chi-square statistic with randomized response applied to cases."""
    noisy_case_row = apply_randomized_response_to_cases(case_row, epsilon)
    chi2_stat, _ = compute_chi2_stat(list(noisy_case_row), control_row)
    return chi2_stat


def simulate_chi2_with_confidence(n_cases, maf, epsilon, control_row, trials=1000, confidence_level=0.95):
    """Run chi-square simulations with randomized response and compute confidence intervals."""
    chi2_stats = [generate_chi2_under_rr(synthesize_case_row_from_maf(maf, n_cases), epsilon, control_row) for _ in range(trials)]
    mean_chi2 = np.mean(chi2_stats)
    std_chi2 = np.std(chi2_stats)
    z_score = norm.ppf(confidence_level)
    high_confidence_range = (max(0, mean_chi2 - z_score * std_chi2), mean_chi2 + z_score * std_chi2)
    low_confidence_range = (max(0, mean_chi2 - 3 * std_chi2), mean_chi2 + 3 * std_chi2)
    return chi2_stats, high_confidence_range, low_confidence_range


# ============= REVISED DECISION LOGIC FUNCTIONS =============

def simulate_expected_retention(n_snps, n_cases, epsilon, control_rows, alpha=0.05,
                                  trials=100, confidence_level=0.95):
    """
    Simulate expected retention rate for given epsilon via Monte Carlo.

    For each trial:
    1. Generate synthetic case rows based on control MAFs
    2. Apply DP noise (randomized response)
    3. Compute GWAS on both original and DP data
    4. Calculate retention rate

    Args:
        n_snps (int): Number of SNPs to simulate
        n_cases (int): Number of cases
        epsilon (float): Privacy parameter
        control_rows (dict): {snp_id: [ctrl_0, ctrl_1, ctrl_2]}
        alpha (float): Significance threshold
        trials (int): Number of Monte Carlo trials
        confidence_level (float): Confidence level for bounds

    Returns:
        tuple: (mean_retention, std_retention, lower_bound)
    """
    retention_rates = []

    for _ in range(trials):
        # Simulate original and DP GWAS, count retained SNPs
        original_sig = 0
        retained = 0

        for snp_id, control_row in control_rows.items():
            maf = get_maf(list(control_row))
            case_row = synthesize_case_row_from_maf(maf, n_cases)

            # Original chi2
            orig_chi2, _ = compute_chi2_stat(list(case_row), list(control_row))
            orig_p = 1 - chi2_dist.cdf(orig_chi2, df=2)

            if orig_p < alpha:
                original_sig += 1

                # DP chi2
                dp_case_row = apply_randomized_response_to_cases(list(case_row), epsilon)
                dp_chi2, _ = compute_chi2_stat(list(dp_case_row), list(control_row))
                dp_p = 1 - chi2_dist.cdf(dp_chi2, df=2)

                if dp_p < alpha:
                    retained += 1

        if original_sig > 0:
            retention_rates.append(retained / original_sig)

    if len(retention_rates) == 0:
        return 0.5, 0.1, 0.25  # Default values if no significant SNPs found

    mean_ret = np.mean(retention_rates)
    std_ret = np.std(retention_rates)
    z = norm.ppf(confidence_level)
    lower_bound = max(0, mean_ret - z * std_ret)

    return mean_ret, std_ret, lower_bound


def check_retention_rate(original_significant, dp_significant, expected_retention,
                         tolerance_factor=0.5):
    """
    Check if actual retention is significantly below expected retention.

    Args:
        original_significant (set): SNP IDs significant in original GWAS
        dp_significant (set): SNP IDs significant in DP GWAS
        expected_retention (float): Expected retention rate from simulation
        tolerance_factor (float): Flag if actual < expected * tolerance_factor

    Returns:
        tuple: (is_large_drift: bool, actual_retention: float)
    """
    if len(original_significant) == 0:
        return False, 1.0

    retained = original_significant.intersection(dp_significant)
    actual_retention = len(retained) / len(original_significant)

    # Flag if actual retention is significantly below expected
    threshold = expected_retention * tolerance_factor
    is_large_drift = actual_retention < threshold

    return is_large_drift, actual_retention


def classify_snp(snp_id, observed_chi2, is_dp_significant,
                 high_confidence_range, low_confidence_range,
                 large_drift=False):
    """
    Classify a SNP based on the decision logic.

    Args:
        snp_id: SNP identifier
        observed_chi2: Chi-square statistic from DP GWAS
        is_dp_significant: Whether SNP is significant in DP GWAS (p < alpha)
        high_confidence_range: (lower, upper) bounds for cut-off
        low_confidence_range: (lower, upper) bounds for extreme drift
        large_drift: Whether overall retention rate indicates large drift

    Returns:
        str: 'PROVGEN_TRUSTED' | 'REGENOV_NEEDED' | 'FLAGGED'
    """
    # Step 1: If large overall drift, FLAG immediately (error in reported statistics)
    if large_drift:
        return 'FLAGGED'

    # Step 2: If not significant in DP GWAS, go to REGenOV
    if not is_dp_significant:
        return 'REGENOV_NEEDED'

    # Step 3: Check if within confidence interval (cut-off)
    if high_confidence_range[0] <= observed_chi2 <= high_confidence_range[1]:
        return 'PROVGEN_TRUSTED'
    else:
        return 'REGENOV_NEEDED'


def evaluate_snps(original_snps, dp_snps, control_rows, epsilon, n_cases_per_snp,
                  expected_retention, alpha=0.05, trials=1000, confidence_level=0.95,
                  retention_tolerance=0.5):
    """
    Evaluate SNPs using the revised decision logic.

    Args:
        original_snps (dict): {snp_id: (chi2_stat, p_value)} from original GWAS
        dp_snps (dict): {snp_id: (chi2_stat, p_value)} from DP GWAS
        control_rows (dict): {snp_id: [ctrl_0, ctrl_1, ctrl_2]}
        epsilon (float): Privacy parameter
        n_cases_per_snp (dict): {snp_id: n_cases}
        expected_retention (float): Expected retention rate from simulation
        alpha (float): Significance threshold
        trials (int): Simulation trials
        confidence_level (float): For cut-off range
        retention_tolerance (float): Flag if actual < expected * tolerance

    Returns:
        tuple: (results_dict, flow_stats_dict)
            results_dict: {
                'PROVGEN_TRUSTED': [snp_ids...],
                'REGENOV_NEEDED': [snp_ids...],
                'FLAGGED': [snp_ids...]  # Large drift - error in reported statistics
            }
            flow_stats_dict: {
                'dp_not_significant': int,
                'outside_confidence_interval': int,
                'within_confidence_interval': int
            }
    """
    results = {'PROVGEN_TRUSTED': [], 'REGENOV_NEEDED': [], 'FLAGGED': []}
    flow_stats = {
        'dp_not_significant': 0,
        'outside_confidence_interval': 0,
        'within_confidence_interval': 0
    }

    # Step 1: Check retention rate vs expected
    original_sig_set = set(original_snps.keys())
    dp_sig_set = {sid for sid, (_, pval) in dp_snps.items() if pval < alpha}
    large_drift, actual_retention = check_retention_rate(
        original_sig_set, dp_sig_set, expected_retention, retention_tolerance
    )
    print(f"  Expected retention: {expected_retention:.2%}")
    print(f"  Actual retention: {actual_retention:.2%}")
    print(f"  Large drift (error in reported stats): {large_drift}")

    # Evaluate each SNP
    for snp_id, (observed_chi2, p_value) in tqdm(original_snps.items(), desc="Classifying SNPs"):
        control_row = control_rows[snp_id]
        n_cases = n_cases_per_snp[snp_id]
        is_dp_significant = snp_id in dp_sig_set

        # Track flow statistics
        if not is_dp_significant:
            flow_stats['dp_not_significant'] += 1

        # Get confidence intervals via simulation
        maf = get_maf(list(control_row))
        _, high_conf, low_conf = simulate_chi2_with_confidence(
            n_cases, maf, epsilon, control_row,
            trials=trials, confidence_level=confidence_level
        )

        # Track confidence interval statistics
        if is_dp_significant:
            if high_conf[0] <= observed_chi2 <= high_conf[1]:
                flow_stats['within_confidence_interval'] += 1
            else:
                flow_stats['outside_confidence_interval'] += 1

        # Classify using revised logic
        decision = classify_snp(
            snp_id, observed_chi2, is_dp_significant,
            high_conf, low_conf, large_drift
        )
        results[decision].append(snp_id)

    return results, flow_stats


# ============= PIPELINE FUNCTIONS =============

def run_regenov_validation(snp_ids, reported_chi2, reported_maf,
                           control_rows, n_cases_per_snp,
                           gwas_method_type='chi2', decimal_digits=6,
                           maf_threshold=0.05):
    """
    Run REGenOV validation: reverse engineer case row and compare MAF.

    Per the paper (REGenOV):
    1. Reconstruct case row via grid search
    2. Compute MAF from reconstructed case row
    3. Compare with reported MAF
    4. If ΔMAF ≈ 0 → TRUSTED, else → FLAGGED

    Args:
        snp_ids: List of SNP IDs to validate
        reported_chi2 (dict): {snp_id: chi2_stat} reported statistics
        reported_maf (dict): {snp_id: maf} reported MAF values
        control_rows (dict): {snp_id: [ctrl_0, ctrl_1, ctrl_2]}
        n_cases_per_snp (dict): {snp_id: n_cases}
        gwas_method_type: 'chi2' or 'odds'
        decimal_digits: Precision for chi2 matching
        maf_threshold: Maximum acceptable ΔMAF for validation

    Returns:
        dict: {snp_id: {'label': 'TRUSTED'|'FLAGGED', 'delta_maf': float, 'reconstructed_maf': float}}
    """
    # Try to import REGenOV module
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
            # Run reverse engineering grid search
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
                # Get best matching case row by MAF
                delta_maf, best_guess = get_best_guess(exact_matches, target_maf)
                reconstructed_maf = get_maf_from_row(best_guess)

                # Decision: ΔMAF ≈ 0 means consistent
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
                # No matching case row found
                results[snp_id] = {
                    'label': 'FLAGGED',
                    'delta_maf': None,
                    'reconstructed_maf': None,
                    'best_guess': None,
                    'note': 'No matching case row found'
                }
        else:
            # REGenOV module not available - mark as needing validation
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
                                  maf_threshold=0.05):
    """
    Run the complete GWAS validation pipeline with revised decision logic.

    Workflow:
    1. Compute GWAS on original and DP-shared data
    2. Check retention rate (large drift detection)
    3. For each significant SNP:
       - If large drift OR not DP-significant OR outside cut-off → REGenOV
       - Else → PROVGEN TRUSTED
    4. REGenOV: Reverse engineer and compare MAF
       - If ΔMAF ≈ 0 → TRUSTED
       - Else → FLAGGED

    Args:
        target_data: Original case genotype matrix
        reference_data: Control genotype matrix
        shared_data: DP-protected case data (from PROVGEN)
        epsilon: Privacy parameter used
        reported_maf: Optional dict {snp_id: maf} of reported MAF values
        gwas_method: 'chi2' or 'odds'
        alpha: Significance threshold
        confidence_level: For cut-off estimation
        retention_threshold: Tolerance for retention rate comparison
        maf_threshold: Maximum acceptable ΔMAF for REGenOV

    Returns:
        dict: {
            'retention_rate': float,
            'classification': {'PROVGEN_TRUSTED': [...], 'REGENOV_NEEDED': [...]},
            'regenov_results': {snp_id: {'label': 'TRUSTED'|'FLAGGED', ...}},
            'summary': {
                'total_significant': int,
                'provgen_trusted': int,
                'regenov_trusted': int,
                'flagged': int
            }
        }
    """
    print("=" * 50)
    print("GWAS Validation Pipeline")
    print("=" * 50)

    # Step 1: Compute GWAS on both original and DP data
    print("\nStep 1: Running GWAS...")
    original_p_values = calc_chi_pvalues(target_data, reference_data)
    dp_p_values = calc_chi_pvalues(shared_data, reference_data)

    # Build SNP data structures
    original_snps = {}  # Significant in original
    dp_snps = {}        # All SNPs with DP stats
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

    # Step 1.5: Simulate expected retention rate for this epsilon
    print("\nStep 1.5: Simulating expected retention rate...")
    n_cases = target_data.shape[0]
    mean_ret, std_ret, lower_bound = simulate_expected_retention(
        len(control_rows), n_cases, epsilon, control_rows,
        alpha=alpha, trials=50, confidence_level=confidence_level
    )
    print(f"  Expected retention: {mean_ret:.2%} +/- {std_ret:.2%}")

    # Step 2-3: Classify SNPs
    print("\nStep 2-3: Classifying SNPs...")
    classification, eval_flow_stats = evaluate_snps(
        original_snps, dp_snps, control_rows, epsilon, n_cases_per_snp,
        expected_retention=mean_ret,
        alpha=alpha, confidence_level=confidence_level,
        retention_tolerance=retention_threshold
    )

    print(f"  PROVGEN_TRUSTED: {len(classification['PROVGEN_TRUSTED'])}")
    print(f"  REGENOV_NEEDED: {len(classification['REGENOV_NEEDED'])}")
    print(f"  FLAGGED (error in reported stats): {len(classification['FLAGGED'])}")

    # Step 4: REGenOV validation (only for REGENOV_NEEDED, not FLAGGED)
    regenov_results = {}
    regenov_snps = classification['REGENOV_NEEDED']

    if regenov_snps:
        print(f"\nStep 4: Running REGenOV on {len(regenov_snps)} SNPs...")

        # Prepare data for REGenOV
        reported_chi2 = {sid: original_snps[sid][0] for sid in regenov_snps}

        # Use provided MAF or compute from target data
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

    # Compile final summary
    regenov_trusted = sum(1 for r in regenov_results.values() if r['label'] == 'TRUSTED')
    regenov_flagged = sum(1 for r in regenov_results.values() if r['label'] == 'FLAGGED')
    # Total flagged = large drift flagged + REGenOV flagged
    total_flagged = len(classification['FLAGGED']) + regenov_flagged
    # Total trusted = PROVGEN trusted + REGenOV trusted
    total_trusted = len(classification['PROVGEN_TRUSTED']) + regenov_trusted

    summary = {
        'total_significant': len(original_snps),
        'provgen_trusted': len(classification['PROVGEN_TRUSTED']),
        'regenov_trusted': regenov_trusted,
        'flagged_large_drift': len(classification['FLAGGED']),
        'flagged_regenov': regenov_flagged,
        'total_flagged': total_flagged
    }

    # Comprehensive flow statistics for decision tree tracking
    flow_stats = {
        'total_significant': len(original_snps),
        'flagged_large_drift': len(classification['FLAGGED']),
        'dp_not_significant': eval_flow_stats['dp_not_significant'],
        'outside_confidence_interval': eval_flow_stats['outside_confidence_interval'],
        'within_confidence_interval': eval_flow_stats['within_confidence_interval'],
        'provgen_trusted': len(classification['PROVGEN_TRUSTED']),
        'regenov_input': len(classification['REGENOV_NEEDED']),
        'regenov_trusted': regenov_trusted,
        'regenov_flagged': regenov_flagged,
        'final_trusted': total_trusted,
        'final_flagged': total_flagged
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

    print("\n=== Decision Flow Statistics ===")
    print(f"  Total significant SNPs: {flow_stats['total_significant']}")
    print(f"  -> Flagged (large drift): {flow_stats['flagged_large_drift']}")
    print(f"  -> DP not significant: {flow_stats['dp_not_significant']}")
    print(f"  -> Outside confidence interval: {flow_stats['outside_confidence_interval']}")
    print(f"  -> Within confidence interval (PROVGEN trusted): {flow_stats['provgen_trusted']}")
    print(f"  -> REGenOV input: {flow_stats['regenov_input']}")
    print(f"     -> REGenOV trusted: {flow_stats['regenov_trusted']}")
    print(f"     -> REGenOV flagged: {flow_stats['regenov_flagged']}")
    print(f"  Final trusted: {flow_stats['final_trusted']}")
    print(f"  Final flagged: {flow_stats['final_flagged']}")
    print("=" * 50)

    return {
        'classification': classification,
        'regenov_results': regenov_results,
        'summary': summary,
        'flow_stats': flow_stats
    }


# Keep backward-compatible function for existing code
def evaluate_snps_for_regenov(significant_snps, control_rows, epsilon, n_cases_per_snp,
                               trials=1000, confidence_level=0.95):
    """
    DEPRECATED: Use evaluate_snps() instead.
    Backward-compatible wrapper for the old function signature.
    """
    # Create mock dp_snps with same significant SNPs (for backward compatibility)
    dp_snps = significant_snps.copy()

    # Estimate expected retention (use a quick approximation for backward compatibility)
    expected_retention = 0.5  # Default assumption

    results, _ = evaluate_snps(
        significant_snps, dp_snps, control_rows, epsilon, n_cases_per_snp,
        expected_retention=expected_retention,
        trials=trials, confidence_level=confidence_level
    )

    # Map new labels to old labels for backward compatibility
    return {
        'PROVGEN_OK': results['PROVGEN_TRUSTED'],
        'REGENOV_NEEDED': results['REGENOV_NEEDED'] + results['FLAGGED'],
        'UNCERTAIN': []
    }


def should_use_regenov(observed_chi2, high_confidence_range, low_confidence_range):
    """DEPRECATED: Use classify_snp() instead."""
    if high_confidence_range[0] <= observed_chi2 <= high_confidence_range[1]:
        return 'PROVGEN_OK'
    elif observed_chi2 < low_confidence_range[0] or observed_chi2 > low_confidence_range[1]:
        return 'REGENOV_NEEDED'
    else:
        return 'UNCERTAIN'


if __name__ == "__main__":
    # Example usage
    print("GWAS Validation Pipeline (Revised Decision Logic)")
    print("=" * 50)
    print("\nUsage: from GWAS_Validation_Pipeline import run_full_validation_pipeline")
    print("\nExample:")
    print("  results = run_full_validation_pipeline(")
    print("      target_data=target_data,")
    print("      reference_data=reference_data,")
    print("      shared_data=shared_data,")
    print("      epsilon=3.0,")
    print("      gwas_method='chi2',")
    print("      alpha=0.05,")
    print("      confidence_level=0.95,")
    print("      retention_threshold=0.5,")
    print("      maf_threshold=0.05")
    print("  )")
    print("\nDecision Flow:")
    print("  1. Check retention rate vs expected for given epsilon")
    print("  2. If large drift → FLAGGED (error in reported statistics)")
    print("  3. If SNP significant in DP GWAS and within cut-off → PROVGEN_TRUSTED")
    print("  4. Otherwise → REGenOV validation (compare ΔMAF)")
    print("\nFinal Labels: TRUSTED or FLAGGED")
