# STRE: Share–Triage–Reverse-Engineer for Privacy-Preserving GWAS Result Verification

This repository provides the reference implementation and experimental evaluation of **STRE**, a framework for **privacy-preserving GWAS result verification** that combines (i) a differentially private sharing mechanism based on **XOR perturbation with Optimal Transport calibration** and (ii) downstream verification logic for assessing the trustworthiness of reported GWAS outcomes.

## What STRE Enables

STRE is designed for settings where researchers want to **enable independent verification** of GWAS findings while **reducing privacy risk** for participants. Concretely, STRE supports evaluating whether published associations are consistent with a privacy-preserving release, without requiring disclosure of raw individual-level genotypes.

## Evaluation Summary

We benchmark STRE against a **Local Differential Privacy (LDP)** baseline and report results across three evaluation dimensions:

1. **Data Utility**  
   How well the perturbed release preserves allele-frequency statistics and downstream signal.

2. **GWAS Reproducibility**  
   The ability to reproduce GWAS outcomes (e.g., significant SNPs) from the privacy-preserving release.

3. **Privacy Protection**  
   Resistance to **membership inference attacks (MIA)** under comparable privacy budgets.

### Example Results (Illustrative)

| Metric | LDP | STRE (Ours) |
|---|---:|---:|
| Utility error (low ε) | ~0.47 | ~0.21 |
| SNP retention (ε = 0.1) | 8% | 42% |
| MIA attack success (ε = 0.1) | 81% | 4% |

Overall, STRE demonstrates a stronger privacy–utility tradeoff at practical privacy levels (e.g., **ε ≤ 1**) compared to the LDP baseline.

## Repository Structure

- `src/` — Core implementation of the STRE mechanism and supporting utilities  
- `experiments/` — Scripts for running utility, GWAS reproducibility, and MIA evaluations  
- `results/` — Generated outputs (figures/tables) (may be gitignored depending on size)  
- `data/` — Optional datasets or download instructions (recommended to keep raw data out of Git)

## Getting Started

### Requirements
- Python 3.9+ (recommended)
- A standard scientific Python stack (NumPy, SciPy, pandas, scikit-learn, etc.)

Install dependencies:
```bash
pip install -r requirements.txt
```

## Repository Structure

```text
.
├── generate_data.py              # Generate perturbed datasets (LDP & STRE)
├── run_experiments.py            # Run utility, GWAS, and MIA experiments
├── analyze_results.py            # Analyze results and generate figures/tables
├── setup.py                      # Package setup
├── setup_environment.py          # Environment setup script
├── requirements.txt
│
├── src/                          # Core implementation
│   ├── provgen/                  # XOR-based DP sharing mechanism (OT-calibrated)
│   ├── regenov/                  # Reverse-engineering validation components
│   └── validation/               # End-to-end GWAS verification pipeline
│
├── scripts/                      # Supporting utilities and benchmarks
│   ├── mp_workers.py             # Multiprocessing worker functions
│   ├── GWAS_Validation_Pipeline.py
│   ├── benchmark_time_complexity.py
│   ├── generate_STRE_figures.py
│   ├── generate_regenov_figures.py
│   └── ...
│
├── data/                         # Data (recommended: do not push raw data to public Git)
│   ├── cleansed/                 # Cleansed baseline genomic datasets
│   │   ├── lactose/              # Lactose intolerance SNPs
│   │   ├── hair/                 # Hair color SNPs
│   │   └── eye/                  # Eye color SNPs
│   ├── ldp/                      # LDP-perturbed datasets (generated)
│   └── proposed/                 # STRE-perturbed datasets (generated)
│
├── outputs/
│   └── results/                  # Experiment outputs (CSV summaries)
│       ├── gwas_df_full.csv
│       ├── mia_experiments_results_full.csv
│       ├── utility_df_full.csv
│       └── statistics_summary.csv
│
├── figures/                      # Main generated figures (PNG/PDF)
├── figures_provgen/              # STRE-specific figures
├── figures_regenov/              # REGenOV-specific figures
├── figures_timing/               # Timing benchmark figures
│
├── tables/                       # Generated tables (CSV/Markdown)
│
├── notebooks/                    # Jupyter notebooks for analysis/inspection
│   ├── Data Sharing Approach.ipynb
│   ├── Reverse Engineering Approach.ipynb
│   └── Cut-Off Estimation.ipynb
│
├── docs/
│   └── papers/                   # Related papers (PDF)
│
├── tests/                        # Unit tests
│
└── analysis_report.md            # Summary of findings and conclusions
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

This generates 10 copies of each dataset at 9 epsilon values for both LDP and STRE methods (540 total files).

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

### Real GWAS Summary-Statistic Experiments

The revision experiments for public GWAS summary statistics are documented in
`docs/real_gwas_experiments.md`. The main entry point is:

```bash
python scripts/run_real_gwas_experiments.py \
  --sumstats /path/to/real_sumstats.tsv.gz \
  --reference-af /path/to/reference_af.tsv.gz \
  --out outputs/real_gwas \
  --subset-sizes 1000,10000,50000,100000,full \
  --grey-rates 0.01,0.05,0.10,0.25,0.50 \
  --regenov-mode proxy \
  --export-qc
```

This writes metrics CSVs, QC-tool exports, and publication-ready plots under
`outputs/real_gwas/`.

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

## License

This project is provided for research purposes.
