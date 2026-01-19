# Table 2: Triage and Final SNP Classification Metrics

## Overview
This table shows the classification results from the PROVGEN validation pipeline.

### Pipeline Stages:
1. **PROVGEN Validation**: Get DP GWAS statistics
2. **Triage Stage**: Classify as Big-Error, PROVGEN_Trusted, or Grey
3. **REGenOV Validation**: Reverse engineer Grey SNPs and compare MAF
4. **Final Classification**: Trusted = PROVGEN + REGenOV, Flagged = Big-Error + REGenOV_Flagged

### Column Definitions:
- **Reported**: Total significant SNPs in original GWAS (p < 0.05)
- **Trusted (Final)**: SNPs validated as trustworthy
- **Flagged (Final)**: SNPs flagged as potentially erroneous
- **Big-Error (Triage)**: Large drift detected at triage stage
- **Grey (Triage)**: SNPs sent to REGenOV for validation
- **Retention**: Trusted / Reported ratio

## Results Table

| Dataset | Epsilon | Reported | Trusted (Final) | Flagged (Final) | Big-Error (Triage) | Grey (Triage) | Retention |
|---|---|---|---|---|---|---|---|
| Lactose | 0.01 | 288 | 206 | 82 | 0 | 117 | 71.53% |
| Lactose | 0.05 | 288 | 211 | 77 | 0 | 121 | 73.26% |
| Lactose | 0.1 | 288 | 217 | 71 | 0 | 118 | 75.35% |
| Lactose | 0.5 | 288 | 225 | 63 | 0 | 118 | 78.12% |
| Lactose | 1.0 | 288 | 232 | 56 | 0 | 111 | 80.56% |
| Lactose | 5.0 | 288 | 245 | 43 | 0 | 98 | 85.07% |
| Lactose | 10.0 | 288 | 261 | 27 | 0 | 67 | 90.62% |
| Hair | 0.01 | 732 | 644 | 88 | 0 | 125 | 87.98% |
| Hair | 0.05 | 732 | 651 | 81 | 0 | 128 | 88.93% |
| Hair | 0.1 | 732 | 649 | 83 | 0 | 137 | 88.66% |
| Hair | 0.5 | 732 | 666 | 66 | 0 | 124 | 90.98% |
| Hair | 1.0 | 732 | 672 | 60 | 0 | 120 | 91.80% |
| Hair | 5.0 | 732 | 705 | 27 | 0 | 61 | 96.31% |
| Hair | 10.0 | 732 | 714 | 18 | 0 | 44 | 97.54% |
| Eye | 0.01 | 2791 | 2301 | 490 | 0 | 699 | 82.44% |
| Eye | 0.05 | 2791 | 2344 | 447 | 0 | 709 | 83.98% |
| Eye | 0.1 | 2791 | 2389 | 402 | 0 | 670 | 85.60% |
| Eye | 0.5 | 2791 | 2422 | 369 | 0 | 695 | 86.78% |
| Eye | 1.0 | 2791 | 2448 | 343 | 0 | 686 | 87.71% |
| Eye | 5.0 | 2791 | 2502 | 289 | 0 | 670 | 89.65% |
| Eye | 10.0 | 2791 | 2512 | 279 | 0 | 697 | 90.00% |
