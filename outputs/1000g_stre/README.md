# 1000 Genomes Phase 3 STRE Pilot Results

We evaluate full STRE on real individual-level genotype matrices from 1000 Genomes Phase 3 using controlled binary-trait benchmarks. Population-label and simulated phenotypes are used only to create case/control association settings; the experiment evaluates STRE's validation behavior on real genotype structure, not disease discovery.

## Pilot Configuration

- Source: 1000 Genomes Phase 3 GRCh37 chr22 VCF and integrated sample panel.
- Matrix: `data/1000g/processed/1000g_chr22_500ind_5000snp_seed42.genotypes.npy`
- Individuals: 500
- SNPs: 5000
- Phenotype: simulated binary phenotype on real genotypes.
- Cases / controls: 242 / 258
- Reported SNPs: 200 selected by alpha/top-k fallback.
- Epsilon sweep: 0.1, 0.5, 1.0, 5.0
- T sweep: 100, 500
- Seeds: 11, 22, 33
- Stage 3 mode: proxy RE with genotype-count consistency checks.

## Main Result Summary

- Metrics rows: 144
- Mean corrupted-run recall: 0.784
- Mean corrupted-run precision: 0.978
- Mean clean false positive rate: 0.001
- Mean SNP retention rate: 0.987
- Mean Grey-set percentage: 0.382
- Mean RE invocation count: 72.6
- Mean total runtime per condition: 0.0202 s
- Mean hamming MIA accuracy: 0.823

## Detection By Corruption

| corruption_type | precision | recall | fpr | fnr | grey_set_percentage | re_invocation_count |
| --- | --- | --- | --- | --- | --- | --- |
| allele_flip | 0.9881 | 1.0000 | 0.0014 | 0.0000 | 0.3662 | 70.6250 |
| clean | 0.0000 | 0.0000 | 0.0013 | 0.0000 | 0.4071 | 75.6667 |
| maf_stat_mismatch | 0.9858 | 0.8167 | 0.0014 | 0.1833 | 0.3742 | 71.5417 |
| row_swap | 0.9444 | 0.2708 | 0.0014 | 0.7292 | 0.4000 | 74.9167 |
| stat_perturbation | 0.9852 | 0.8333 | 0.0014 | 0.1667 | 0.3767 | 72.0833 |
| uniform_chi_square_shift | 0.9881 | 1.0000 | 0.0014 | 0.0000 | 0.3662 | 70.6250 |

## Behavior By Epsilon

| epsilon | precision | recall | fpr | grey_set_percentage | snp_retention_rate | mia_hamming_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 0.8333 | 0.6528 | 0.0000 | 0.3103 | 0.9900 | 0.4875 |
| 0.5000 | 0.8228 | 0.6528 | 0.0009 | 0.5639 | 0.9817 | 0.8108 |
| 1.0000 | 0.8228 | 0.6528 | 0.0009 | 0.5869 | 0.9783 | 0.9933 |
| 5.0000 | 0.7822 | 0.6556 | 0.0036 | 0.0658 | 1.0000 | 1.0000 |

## Files

- Raw metrics: `metrics/1000g_stre_metrics.csv`
- Summary by corruption: `metrics/summary_by_corruption.csv`
- Summary by epsilon: `metrics/summary_by_epsilon.csv`
- Summary by T: `metrics/summary_by_T.csv`
- Baseline and corrupted summaries: `summaries/`
- Figures: `figures/`

## Reproduction Commands

Prepare chr22 pilot matrix:

```bash
python scripts/1000g/prepare_1000g_chr22.py \
  --download \
  --max-individuals 500 \
  --max-snps 5000 \
  --seed 42
```

Run the pilot sweep:

```bash
python scripts/1000g/run_1000g_stre.py \
  --genotype-matrix data/1000g/processed/1000g_chr22_500ind_5000snp_seed42.genotypes.npy \
  --variants data/1000g/processed/1000g_chr22_500ind_5000snp_seed42.variants.tsv \
  --samples data/1000g/processed/1000g_chr22_500ind_5000snp_seed42.samples.tsv \
  --out outputs/1000g_stre \
  --phenotype-mode simulated \
  --epsilons 0.1,0.5,1.0,5.0 \
  --T 100,500 \
  --seeds 11,22,33 \
  --corruptions clean,stat_perturbation,uniform_chi_square_shift,row_swap,maf_stat_mismatch,allele_flip \
  --top-k 200 \
  --min-reported 50 \
  --re-mode proxy \
  --run-mia
```

## Interpretation Notes

This pilot supports the revision claim that STRE can be evaluated end-to-end on a larger real individual-level genotype matrix. It should be framed as a controlled validation benchmark. It is not a disease GWAS, does not identify clinical associations, and should not be described as diabetes, cancer, or any other trait discovery.

Row-swap detection is weaker than statistic shifts, MAF/stat mismatches, and allele flips in this pilot because swapped top-k rows can have similar association profiles. That is a useful benchmark limitation to report and motivates either larger reported sets, stricter count/stat consistency checks, or exact REGenOV on selected Grey SNPs when feasible.
