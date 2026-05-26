# STRE vs Summary-Statistic QC Tools

This comparison uses the same 1000 Genomes Phase 3 chr22 clean and corrupted reported GWAS summary-statistic files as the STRE medium benchmark. The phenotype is simulated only to create a controlled case/control association setting; this is not a disease-discovery experiment.

Correct claim: STRE is complementary to summary-statistic QC tools, not a replacement. STRE detects errors that create disagreement with DP-reproduced cohort evidence or MAF/statistic inconsistency, while summary-statistic QC tools detect formatting, allele, frequency, and LD-based inconsistencies.

## Inputs

Representative condition for STRE metrics: epsilon=1.0, seed=11, T=100.

Exported files:

- `exports/clean.sumstats.tsv.gz`
- `exports/chisq_shift.sumstats.tsv.gz`
- `exports/allele_flip.sumstats.tsv.gz`
- `exports/maf_stat_mismatch.sumstats.tsv.gz`
- `exports/row_swap.sumstats.tsv.gz`
- `exports/statistic_perturbation.sumstats.tsv.gz`
- `exports/reference_af.tsv.gz`
- `exports/dentist_cojo/*.dentist_cojo.tsv.gz`

Ground-truth corrupted SNP lists are in `ground_truth/`.

## Corruption Definitions

- Clean: no injected corruption.
- Uniform chi-square shift: selected SNP chi-square statistics are multiplied by the configured shift factor and p-values are recomputed.
- Allele flip: selected SNP effect and other alleles are swapped; beta/OR/EAF are updated consistently with the flip.
- MAF/stat mismatch: selected SNP EAF/MAF values are replaced from another SNP while statistics are kept.
- Row swap: selected statistic columns are randomly swapped within the reported set R.
- Statistic perturbation: selected test statistics are multiplied by random factors and p-values are recomputed.

## Tool Versions and Status

R version was checked with `Rscript`. Package installation was attempted into `qc_comparison/r_libs`.

Install status:

```text
         tool  install_attempted install_status                                                                                                              install_command                                                                                                                                                               notes
  BiocManager               True      installed   install.packages('BiocManager', repos='https://cloud.r-project.org', lib='outputs/1000g_stre_medium/qc_comparison/r_libs')                                                                                                                                                                 NaN
MungeSumstats               True         failed                                                               BiocManager::install('MungeSumstats', ask=FALSE, update=FALSE)                                                                                                                               Bioconductor install failed; see log.
CheckSumStats               True         failed install.packages('CheckSumStats', repos='https://cloud.r-project.org', lib='outputs/1000g_stre_medium/qc_comparison/r_libs')                                                                                                                                           See install_qc_tools.log.
      DENTIST              False missing_binary                                                                                                         Sys.which('DENTIST') DENTIST is a command-line tool; the binary was not available on PATH. Earlier CRAN install attempt is retained in the log but is not used by the execution wrapper.
```

Tool completion status:

```text
       method                 tool_status
CheckSumStats export_only_missing_package
      DENTIST  export_only_missing_binary
MungeSumstats export_only_missing_package
         STRE                   completed
```

## Commands Run

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/export_qc_sumstats.py --medium-output outputs/1000g_stre_medium --qc-output outputs/1000g_stre_medium/qc_comparison
Rscript scripts/1000g/install_qc_tools.R outputs/1000g_stre_medium/qc_comparison
Rscript scripts/1000g/run_qc_tools.R outputs/1000g_stre_medium/qc_comparison
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/aggregate_qc_results.py --medium-output outputs/1000g_stre_medium --qc-output outputs/1000g_stre_medium/qc_comparison
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/plot_qc_comparison.py --qc-output outputs/1000g_stre_medium/qc_comparison
```

## Metrics and Thresholds

STRE flags use the existing final STRE flag: Stage 2 direct consistency checks plus Stage 3 proxy RE over Grey SNPs. Clean precision/recall are undefined and are not reported; clean FPR and clean false flags are used instead.

For third-party QC tools, no binary flag threshold was applied because the tools did not successfully run. If tools are installed later, the aggregation should map each tool's warning or failure categories to binary flags and document that mapping.

## Detection Matrix

See `metrics/qc_detection_matrix.csv` and `figures/qc_detection_matrix.pdf`.

## Results Paragraph

In the representative epsilon=1.0, seed=11, T=100 comparison, STRE completed on all clean and corrupted summary-statistic files with clean FPR 0.000, recall 1.000 for uniform chi-square shift, recall 1.000 for allele flip, 0.932 for MAF/stat mismatch, and 0.590 for row swap. MungeSumstats, CheckSumStats, and DENTIST-compatible inputs were exported, but the external QC tools were not executed successfully in this run.

## Discussion Paragraph

STRE and summary-statistic QC tools should be interpreted as complementary. STRE is strongest on errors that induce disagreement with DP-reproduced cohort evidence or MAF/statistic inconsistency, while summary-statistic QC tools are useful for allele, formatting, reference-frequency, and LD-consistency checks. STRE should be deployed alongside, not instead of, existing GWAS summary-statistic QC tools.

## Export-Only Statement

We prepared QC-tool-compatible exports for DENTIST/CheckSumStats/MungeSumstats, but tool execution was not completed because MungeSumstats and CheckSumStats were not available as loadable R packages, and the DENTIST command-line binary and PLINK LD reference were not available in this environment. These exports support reproducibility and future comparison, but we do not report detection metrics for tools that were not successfully run.

## Limitations

- Third-party QC detection rates are not reported unless the tool completed.
- DENTIST requires an LD reference in the correct format; no LD-reference run completed here.
- DENTIST is treated as an external command-line tool, not an R package, in the execution wrapper.
- CheckSumStats and MungeSumstats package APIs may vary by installed version.
- This experiment evaluates validation behavior on real genotype structure, not clinical disease discovery.
