"""
Generate Table 2: Triage and Final SNP Classification Metrics

This script runs the ACTUAL validation pipeline (GWAS_Validation_Pipeline.py)
for all (dataset, epsilon) combinations and collects real classification metrics.

NO ESTIMATES OR HEURISTICS - All values come from running the real pipeline.

Pipeline Flow:
1. PROVGEN Validation: Get DP GWAS statistics
2. Triage Stage: Classify as Big-Error, PROVGEN_Trusted, or Grey
3. REGenOV Validation: For Grey SNPs, reverse engineer and compare MAF
4. Final Classification: Trusted (Final) = PROVGEN + REGenOV, Flagged (Final) = Big-Error + REGenOV_Flagged

Output Columns:
- Dataset: lactose, hair, eye
- Epsilon (ε_e): Effective epsilon value
- Reported: Total significant SNPs (p < 0.05 in original GWAS)
- Trusted (Final): PROVGEN_Trusted + REGenOV_Trusted
- Flagged (Final): Big-Error + REGenOV_Flagged
- Big-Error (Triage): Large drift flagged at triage
- Grey (Triage): SNPs sent to REGenOV validation
- Retention: trusted_final / reported
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from mp_workers import (
    DATASET, epsilon_bases, load_target_data, load_shared_data, load_reference_data
)

# Import the ACTUAL validation pipeline
from GWAS_Validation_Pipeline import run_full_validation_pipeline


def run_validation_for_table2(dataset, epsilon, alpha=0.05, confidence_level=0.95,
                               retention_threshold=0.5, maf_threshold=0.05,
                               trials_for_cutoff=100):
    """
    Run the ACTUAL validation pipeline and collect Table 2 metrics.

    This calls the real run_full_validation_pipeline function which:
    - Computes actual GWAS statistics
    - Runs actual chi-square simulations for cut-off estimation
    - Runs actual REGenOV grid search for Grey SNPs

    Args:
        dataset: DATASET enum value
        epsilon: Effective epsilon value
        alpha: GWAS significance threshold
        confidence_level: For cut-off estimation
        retention_threshold: Tolerance for retention rate comparison
        maf_threshold: Maximum acceptable delta-MAF for REGenOV
        trials_for_cutoff: Number of simulation trials for cut-off

    Returns:
        dict with real metrics from the pipeline
    """
    # Load data
    total_epsilon = epsilon * epsilon_bases[dataset]

    try:
        target_data = load_target_data(dataset)
        reference_data = load_reference_data(dataset)
        shared_data = load_shared_data(dataset, total_epsilon, index=0, method='proposed')
    except FileNotFoundError as e:
        print(f"    Error loading data for {dataset.name} eps={epsilon}: {e}")
        return None

    # Run the ACTUAL validation pipeline
    print(f"    Running actual validation pipeline...")
    results = run_full_validation_pipeline(
        target_data=target_data,
        reference_data=reference_data,
        shared_data=shared_data,
        epsilon=epsilon,
        gwas_method='chi2',
        alpha=alpha,
        confidence_level=confidence_level,
        retention_threshold=retention_threshold,
        maf_threshold=maf_threshold
    )

    # Extract metrics from actual pipeline results
    summary = results['summary']
    flow_stats = results['flow_stats']

    trusted_final = flow_stats['final_trusted']
    flagged_final = flow_stats['final_flagged']
    reported = summary['total_significant']

    return {
        'reported': reported,
        'trusted_final': trusted_final,
        'flagged_final': flagged_final,
        'big_error': summary['flagged_large_drift'],
        'grey': flow_stats['regenov_input'],
        'provgen_trusted': summary['provgen_trusted'],
        'regenov_trusted': summary['regenov_trusted'],
        'regenov_flagged': summary['flagged_regenov'],
        'retention': trusted_final / reported if reported > 0 else 0.0
    }


def generate_table2():
    """Generate Table 2 for all datasets and epsilon values using ACTUAL pipeline."""
    print("=" * 60)
    print("Generating Table 2: Triage/Final SNP Classification Metrics")
    print("Using ACTUAL validation pipeline (no estimates)")
    print("=" * 60)

    datasets = [DATASET.lactose, DATASET.hair, DATASET.eye]
    epsilons = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]

    results = []

    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"Processing {dataset.value}...")
        print(f"{'='*60}")

        for epsilon in epsilons:
            print(f"\n  Epsilon = {epsilon}")
            metrics = run_validation_for_table2(dataset, epsilon)

            if metrics is None:
                print(f"    Skipped due to data loading error")
                continue

            results.append({
                'Dataset': dataset.value.capitalize(),
                'Epsilon': epsilon,
                'Reported': metrics['reported'],
                'Trusted (Final)': metrics['trusted_final'],
                'Flagged (Final)': metrics['flagged_final'],
                'Big-Error (Triage)': metrics['big_error'],
                'Grey (Triage)': metrics['grey'],
                'PROVGEN Trusted': metrics['provgen_trusted'],
                'REGenOV Trusted': metrics['regenov_trusted'],
                'REGenOV Flagged': metrics['regenov_flagged'],
                'Retention': f"{metrics['retention']:.2%}"
            })

            print(f"    Results: Reported={metrics['reported']}, "
                  f"Trusted={metrics['trusted_final']}, Flagged={metrics['flagged_final']}, "
                  f"Retention={metrics['retention']:.2%}")

    # Create DataFrame
    df = pd.DataFrame(results)

    # Save CSV
    output_dir = Path(__file__).parent.parent / 'tables'
    output_dir.mkdir(exist_ok=True)

    csv_path = output_dir / 'table2_triage_metrics.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n{'='*60}")
    print(f"Saved CSV: {csv_path}")

    # Generate Markdown table
    md_content = """# Table 2: Triage and Final SNP Classification Metrics

## Overview
This table shows the classification results from the ACTUAL PROVGEN validation pipeline.
All values are from real pipeline runs - NO estimates or heuristics.

### Pipeline Stages:
1. **PROVGEN Validation**: Compute GWAS on DP-protected data
2. **Triage Stage**: Classify based on retention rate and confidence intervals
3. **REGenOV Validation**: Grid search + MAF comparison for Grey SNPs
4. **Final Classification**: Trusted = PROVGEN + REGenOV, Flagged = Big-Error + REGenOV_Flagged

### Column Definitions:
- **Reported**: Total significant SNPs in original GWAS (p < 0.05)
- **Trusted (Final)**: SNPs validated as trustworthy
- **Flagged (Final)**: SNPs flagged as potentially erroneous
- **Big-Error (Triage)**: Large drift detected at triage stage
- **Grey (Triage)**: SNPs sent to REGenOV for validation
- **Retention**: Trusted / Reported ratio

## Results Table

"""

    # Add table header
    cols = ['Dataset', 'Epsilon', 'Reported', 'Trusted (Final)', 'Flagged (Final)',
            'Big-Error (Triage)', 'Grey (Triage)', 'Retention']
    md_content += '| ' + ' | '.join(cols) + ' |\n'
    md_content += '|' + '|'.join(['---'] * len(cols)) + '|\n'

    # Add rows
    for _, row in df.iterrows():
        values = [str(row[col]) for col in cols]
        md_content += '| ' + ' | '.join(values) + ' |\n'

    md_path = output_dir / 'table2_formatted.md'
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"Saved Markdown: {md_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("Table 2 Summary")
    print("=" * 60)
    print(df.to_string(index=False))

    return df


if __name__ == '__main__':
    generate_table2()
