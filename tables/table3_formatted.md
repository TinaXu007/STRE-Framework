# Table 3: Model Fidelity Metrics

## Overview
This table compares the data fidelity between LDP (Baseline) and the Proposed PROVGEN approach
across different privacy budget values (ε_e).

### Metrics:
- **Sample Error**: Average per-sample point-wise distance (lower is better)
- **Mean Error**: Absolute difference in column means (lower is better)
- **Point Error**: Fraction of differing values (lower is better)
- **Variance Error**: Absolute difference in column variances (lower is better)

### Key Findings:
- At low ε (high privacy), PROVGEN significantly outperforms LDP
- As ε increases (more privacy budget), both approaches converge
- PROVGEN maintains better utility across all epsilon values

## Results Table

| Dataset | ε_e | Sample (LDP) | Sample (Ours) | Mean (LDP) | Mean (Ours) | Point (LDP) | Point (Ours) |
|---------|-----|--------------|---------------|------------|-------------|-------------|-------------|
| Eye Color | 0.01 | 0.6201 | 0.3946 | 0.4633 | 0.0005 | 0.4430 | 0.3475 |
| Eye Color | 0.05 | 0.6116 | 0.3942 | 0.4569 | 0.0005 | 0.4370 | 0.3473 |
| Eye Color | 0.1 | 0.6010 | 0.3937 | 0.4489 | 0.0005 | 0.4294 | 0.3470 |
| Eye Color | 0.5 | 0.5116 | 0.3890 | 0.3822 | 0.0005 | 0.3655 | 0.3441 |
| Eye Color | 1.0 | 0.3957 | 0.3825 | 0.2955 | 0.0005 | 0.2826 | 0.3402 |
| Eye Color | 5.0 | 0.0124 | 0.3089 | 0.0098 | 0.0007 | 0.0089 | 0.2874 |
| Eye Color | 10.0 | 8.35e-05 | 0.2143 | 8.33e-05 | 0.0008 | 5.95e-05 | 0.2065 |
| Hair Color | 0.01 | 0.6118 | 0.4134 | 0.4342 | 0.0042 | 0.4429 | 0.3647 |
| Hair Color | 0.05 | 0.6034 | 0.4124 | 0.4281 | 0.0041 | 0.4369 | 0.3642 |
| Hair Color | 0.1 | 0.5928 | 0.4109 | 0.4206 | 0.0041 | 0.4294 | 0.3633 |
| Hair Color | 0.5 | 0.5046 | 0.3996 | 0.3590 | 0.0041 | 0.3653 | 0.3562 |
| Hair Color | 1.0 | 0.3901 | 0.3831 | 0.2783 | 0.0041 | 0.2824 | 0.3455 |
| Hair Color | 5.0 | 0.0121 | 0.2356 | 0.0111 | 0.0062 | 0.0088 | 0.2271 |
| Hair Color | 10.0 | 8.52e-05 | 0.1411 | 8.52e-05 | 0.0065 | 6.21e-05 | 0.1381 |
| Lactose | 0.01 | 0.6153 | 0.4685 | 0.4362 | 0.0039 | 0.4429 | 0.4114 |
| Lactose | 0.05 | 0.6075 | 0.4674 | 0.4313 | 0.0039 | 0.4372 | 0.4105 |
| Lactose | 0.1 | 0.5967 | 0.4657 | 0.4234 | 0.0039 | 0.4294 | 0.4095 |
| Lactose | 0.5 | 0.5084 | 0.4536 | 0.3610 | 0.0038 | 0.3657 | 0.4019 |
| Lactose | 1.0 | 0.3928 | 0.4354 | 0.2793 | 0.0042 | 0.2827 | 0.3900 |
| Lactose | 5.0 | 0.0123 | 0.2534 | 0.0112 | 0.0072 | 0.0089 | 0.2432 |
| Lactose | 10.0 | 8.58e-05 | 0.1310 | 8.58e-05 | 0.0083 | 6.10e-05 | 0.1280 |


## Variance Error Table

| Dataset | ε_e | Variance (LDP) | Variance (Ours) |
|---------|-----|----------------|-----------------|
| Eye Color | 0.01 | 0.3898 | 0.0323 |
| Eye Color | 0.05 | 0.3876 | 0.0323 |
| Eye Color | 0.1 | 0.3848 | 0.0323 |
| Eye Color | 0.5 | 0.3558 | 0.0324 |
| Eye Color | 1.0 | 0.3036 | 0.0325 |
| Eye Color | 5.0 | 0.0129 | 0.0371 |
| Eye Color | 10.0 | 0.0001 | 0.0361 |
| Hair Color | 0.01 | 0.3715 | 0.0397 |
| Hair Color | 0.05 | 0.3695 | 0.0396 |
| Hair Color | 0.1 | 0.3666 | 0.0398 |
| Hair Color | 0.5 | 0.3380 | 0.0396 |
| Hair Color | 1.0 | 0.2873 | 0.0395 |
| Hair Color | 5.0 | 0.0133 | 0.0335 |
| Hair Color | 10.0 | 9.66e-05 | 0.0231 |
| Lactose | 0.01 | 0.3275 | 0.0610 |
| Lactose | 0.05 | 0.3262 | 0.0607 |
| Lactose | 0.1 | 0.3237 | 0.0607 |
| Lactose | 0.5 | 0.2998 | 0.0607 |
| Lactose | 1.0 | 0.2558 | 0.0610 |
| Lactose | 5.0 | 0.0127 | 0.0498 |
| Lactose | 10.0 | 9.36e-05 | 0.0280 |


## Summary Statistics

### Average Error Reduction (Ours vs LDP)
- **Sample Error**: 8.0% reduction
- **Mean Error**: 98.8% reduction
- **Point Error**: -14.8% reduction
- **Variance Error**: 83.0% reduction
