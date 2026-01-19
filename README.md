# PROVGEN: Privacy-Preserving Genomic Data Sharing

This repository contains the implementation and experimental evaluation of PROVGEN, a privacy-preserving genomic data sharing mechanism based on XOR perturbation with optimal transport.

## Overview

PROVGEN addresses the challenge of sharing genomic data while protecting individual privacy. It compares the proposed XOR-mechanism approach against Local Differential Privacy (LDP) across three key metrics:

1. **Data Utility** - How accurately the perturbed data preserves allele frequencies
2. **GWAS Reproducibility** - Ability to reproduce genome-wide association study results
3. **Privacy Protection** - Resistance against membership inference attacks (MIA)

## Key Findings

| Metric | LDP | PROVGEN (Ours) |
|--------|-----|----------------|
| Utility (low epsilon) | ~0.47 error | ~0.21 error |
| GWAS Retention (epsilon=0.1) | 8% | 42% |
| MIA Resistance (epsilon=0.1) | 81% attack success | 4% attack success |

PROVGEN achieves significantly better privacy-utility tradeoff at practical privacy levels (epsilon <= 1).

## Repository Structure

```
.
├── generate_data.py              # Generate perturbed datasets (LDP & PROVGEN)
├── run_experiments.py            # Run utility, GWAS, and MIA experiments
├── analyze_results.py            # Analyze results and generate figures
├── setup.py                      # Package setup
├── setup_environment.py          # Environment setup script
├── requirements.txt
│
├── src/                          # Source modules
│   ├── provgen/                  # PROVGEN XOR mechanism
│   ├── regenov/                  # Reverse engineering validation
│   └── validation/               # GWAS validation pipeline
│
├── scripts/                      # Utility scripts
│   ├── mp_workers.py             # Multiprocessing worker functions
│   ├── GWAS_Validation_Pipeline.py
│   ├── benchmark_time_complexity.py
│   ├── generate_provgen_figures.py
│   ├── generate_regenov_figures.py
│   └── ...
│
├── data/
│   ├── cleansed/                 # Original cleansed genomic data
│   │   ├── lactose/              # Lactose intolerance SNPs
│   │   ├── hair/                 # Hair color SNPs
│   │   └── eye/                  # Eye color SNPs
│   ├── ldp/                      # LDP-perturbed data
│   └── proposed/                 # PROVGEN-perturbed data
│
├── outputs/
│   └── results/                  # Experiment results
│       ├── gwas_df_full.csv
│       ├── mia_experiments_results_full.csv
│       ├── utility_df_full.csv
│       └── statistics_summary.csv
│
├── figures/                      # Main generated figures (PNG & PDF)
├── figures_provgen/              # PROVGEN-specific figures
├── figures_regenov/              # REGenOV-specific figures
├── figures_timing/               # Timing benchmark figures
│
├── tables/                       # Generated tables (CSV & markdown)
│
├── notebooks/                    # Jupyter notebooks
│   ├── Data Sharing Approach.ipynb
│   ├── Reverse Engineering Approach.ipynb
│   └── Cut-Off Estimation.ipynb
│
├── docs/
│   └── papers/                   # Research papers (PDF)
│
├── tests/                        # Unit tests
│
└── analysis_report.md            # Summary of findings
```

## Requirements

- Python 3.8+
- NumPy
- Pandas
- SciPy
- Matplotlib
- scikit-learn
- XGBoost
- tqdm

Install dependencies:
```bash
pip install -r requirements.txt
```

## Reproducing Results

### Step 1: Generate Perturbed Datasets

```bash
python generate_data.py
```

This generates 10 copies of each dataset at 9 epsilon values for both LDP and PROVGEN methods (540 total files).

### Step 2: Run Experiments

```bash
python run_experiments.py
```

This runs:
- Utility experiments (allele frequency error)
- GWAS validation (chi-square and odds ratio tests)
- MIA attacks (hamming distance, decision tree, random forest, XGBoost, SVM)

### Step 3: Analyze Results and Generate Figures

```bash
python analyze_results.py
```

This generates:
- `figures/fig1_utility_tradeoff.png` - Privacy-utility tradeoff
- `figures/fig2_gwas.png` - GWAS reproducibility
- `figures/fig3_mia.png` - MIA attack resistance
- `figures/fig4_utility_breakdown.png` - Utility metrics detail
- `figures/fig_gwas_*.png` - GWAS validation (4 paper-format figures: chi2/odds × flipping/noise)
- `figures/fig6_mia_paper_format.png` - MIA resistance (paper format)
- `statistics_summary.csv` - Statistical significance tests
- `analysis_report.md` - Summary report

## Datasets

| Dataset | Description | SNPs |
|---------|-------------|------|
| Lactose | Lactose intolerance variants | 9,091 |
| Hair | Hair color variants | 9,389 |
| Eye | Eye color variants | 28,396 |

## Privacy Parameters

The effective epsilon (epsilon_e) ranges from 0.01 to 100, calculated as:
```
epsilon_total = epsilon_e * num_SNPs
```

Lower epsilon provides stronger privacy but reduces utility.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{provgen2024,
  title={PROVGEN: Privacy-Preserving Genomic Data Sharing with Optimal Transport},
  author={...},
  journal={...},
  year={2024}
}
```

## License

This project is provided for research purposes.
