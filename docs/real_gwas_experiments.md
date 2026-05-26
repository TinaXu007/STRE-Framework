# Real GWAS Summary-Statistic Experiments

This document reproduces the new real-data experiments for the STRE revision.
The pipeline accepts GWAS Catalog, OpenGWAS-style, and Neale Lab UK Biobank
summary-statistics TSV/CSV files, including `.gz` files.

## 1. Prepare Inputs

Expected summary-stat columns are standardized to:

```text
rsid, chr, pos, effect_allele, other_allele, beta_or_or, se, p,
maf, eaf, n, n_cases, n_controls
```

Common aliases such as `SNP`, `CHR`, `BP`, `A1`, `A2`, `BETA`, `SE`,
`P`, `FRQ`, `effect_allele_frequency`, `hm_rsid`, and Neale-style
`variant` are handled automatically.

Reference allele frequencies may come from 1000 Genomes, gnomAD, or a custom
table with `rsid` or `chr,pos` plus allele-frequency columns. If effect and
other alleles are present, the pipeline uses them to detect swapped alleles
and strand flips.

## 2. Run Real-Data Corruption and Scalability Experiments

Smoke test on the first 20k rows:

```bash
python scripts/run_real_gwas_experiments.py \
  --sumstats /path/to/real_sumstats.tsv.gz \
  --reference-af /path/to/reference_af.tsv.gz \
  --out outputs/real_gwas_smoke \
  --max-rows 20000 \
  --subset-sizes 1000,10000,full \
  --regenov-mode proxy \
  --export-qc
```

Full paper run:

```bash
python scripts/run_real_gwas_experiments.py \
  --sumstats /path/to/real_sumstats.tsv.gz \
  --reference-af /path/to/reference_af.tsv.gz \
  --out outputs/real_gwas \
  --subset-sizes 1000,10000,50000,100000,full \
  --grey-rates 0.01,0.05,0.10,0.25,0.50 \
  --corruptions none,uniform_chi_square_inflation,random_snp_row_swap,maf_statistic_mismatch,allele_strand_flip,p_value_truncation \
  --corruption-fraction 0.05 \
  --regenov-mode proxy \
  --export-qc
```

Exact REGenOV is available for feasible subsets when summary statistics include
or can support HWE-estimated case/control counts:

```bash
python scripts/run_real_gwas_experiments.py \
  --sumstats /path/to/real_sumstats.tsv.gz \
  --reference-af /path/to/reference_af.tsv.gz \
  --out outputs/real_gwas_exact_1k \
  --subset-sizes 1000 \
  --regenov-mode exact \
  --exact-limit 1000
```

For public summary statistics without genotype count rows, the scalable default
is `--regenov-mode proxy`. It estimates the allele-frequency shift implied by
the reported chi-square statistic and compares it with reported/reference allele
frequency. Use exact mode only when the sample size and SNP count are tractable.

## 3. Outputs

The main metrics file is:

```text
outputs/real_gwas/metrics/real_gwas_metrics.csv
```

It contains:

```text
subset_size, n_snps, corruption_type, strategy, grey_rate,
runtime_seconds, memory_mb, flagged_rate, detection_rate,
false_positive_rate, precision, tp, fp, tn, fn, regenov_snps
```

Generated figures are written to:

```text
outputs/real_gwas/figures/
```

The harmonized clean summary-stat file is:

```text
outputs/real_gwas/harmonized/harmonized_clean.tsv.gz
```

QC tool exports are written to:

```text
outputs/real_gwas/qc_exports/
```

with one file each for MungeSumstats, CheckSumStats, and DENTIST.

## 4. Run External QC Tools

MungeSumstats:

```bash
Rscript scripts/r_qc/run_mungesumstats.R \
  outputs/real_gwas/qc_exports/subset_full.none.mungesumstats.tsv.gz \
  outputs/real_gwas/qc_results/mungesumstats \
  GRCh37
```

CheckSumStats:

```bash
Rscript scripts/r_qc/run_checksummstats.R \
  outputs/real_gwas/qc_exports/subset_full.none.checksummstats.tsv.gz \
  outputs/real_gwas/qc_results/checksummstats
```

DENTIST requires a matching LD reference:

```bash
Rscript scripts/r_qc/run_dentist.R \
  outputs/real_gwas/qc_exports/subset_full.none.dentist.tsv.gz \
  /path/to/ld_reference_prefix \
  outputs/real_gwas/qc_results/dentist
```

Collect the external QC runtimes with `/usr/bin/time` or the scheduler runtime
logs and add them to the comparison table beside `real_gwas_metrics.csv`.

## 5. Suggested Table/Figure Mapping

- Table: scalability by subset size and strategy from `real_gwas_metrics.csv`.
- Figure: runtime vs SNP count from `fig_real_gwas_runtime`.
- Figure: corruption detection rate from `fig_real_gwas_detection`.
- Figure: selective RE workload by Grey-set rate from `fig_real_gwas_greyset_load`.
