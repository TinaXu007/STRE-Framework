# 1000 Genomes STRE Paper-Revision Results

## Metadata

- Dataset source: 1000 Genomes Phase 3 GRCh37.
- Chromosome(s): chr22.
- Individuals after QC: 2504.
- SNPs after QC: 50000.
- Phenotype construction: simulated binary phenotype on real genotypes.
- Cases / controls: 1268 / 1236.
- Reported SNP set R: 2344.
- Epsilon values: 0.01, 0.05, 0.1, 0.5, 1, 5, 10.
- T values: 100, 500.
- Seeds: 11, 22, 33.
- Corruptions: allele_flip, clean, maf_stat_mismatch, row_swap, stat_perturbation, uniform_chi_square_shift.
- Stage 1 PROVGEN ran: yes.
- Stage 3 mode: proxy RE, not exact REGenOV unless the exact backend is installed.

## Manuscript-Ready Paragraphs

### A. 1000 Genomes Full-STRE Benchmark

On the 1000 Genomes Phase 3 chr22 benchmark with 2,504 individuals and 50,000 SNPs, STRE achieved zero false flags on clean data, precision of 1.000 on corrupted runs, and overall recall of 0.874, while retaining 99.6% of reported SNP signals. STRE detected allele flips and uniform chi-square shifts with 1.000 and 1.000 recall, respectively, MAF/statistic mismatches with 0.929 recall, statistic perturbations with 0.825 recall, and row swaps with 0.617 recall. These results indicate that STRE acts as a conservative verifier: it rarely flags clean findings while detecting most reporting errors that induce statistic drift or allele-frequency inconsistency.

### B. Ablation Study

Full STRE preserved the same aggregate recall as Proxy-RE-all (0.874) while reducing proxy-RE calls by 96.3% relative to applying proxy RE to every reported SNP. The best fixed-threshold baseline used threshold 0.20 and had recall 0.817 with clean FPR 0.720, showing the cost of epsilon-independent calibration.

### C. Epsilon Sensitivity

Across epsilon values {0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0}, clean FPR remained 0.000 with 0 clean false flags. In the strong-privacy regime epsilon <= 1, mean SNP retention was 99.5%. Higher epsilon values are included as utility-reference settings and should not be framed as recommended deployment settings.

### D. Runtime Scaling

At epsilon=1.0, total runtime increased from 0.069s at 5,000 SNPs to 0.665s at 50,000 SNPs, with Stage 1 and DP-GWAS dominating runtime. On 1000 Genomes chr22 subsets up to 50,000 SNPs, STRE scales predictably with SNP count, with Stages 1-2 dominated by genotype-matrix processing and Stage 3 dominated by the number of Grey SNPs.

### E. Row-Swap Limitation

Row swaps were the weakest corruption class because swapping reported rows within R can leave a SNP statistically plausible when MAF and association profiles are similar. STRE detects statistical and structural inconsistency; it is not a cryptographic file-integrity checker.

## Reproduction Commands

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/prepare_1000g_chr22.py --download --max-individuals 0 --max-snps 50000 --seed 42
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/run_1000g_stre.py --genotype-matrix data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.genotypes.npy --variants data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.variants.tsv --samples data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.samples.tsv --out outputs/1000g_stre_medium --phenotype-mode simulated --epsilons 0.01,0.05,0.1,0.5,1.0,5.0,10.0 --T 100,500 --seeds 11,22,33 --corruptions clean,uniform_chi_square_shift,allele_flip,stat_perturbation,maf_stat_mismatch,row_swap --top-k 500 --min-reported 50 --chi-square-shift-factor 1.30 --re-mode proxy --run-mia
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/run_1000g_ablation.py --output outputs/1000g_stre_medium --epsilons 0.01,0.05,0.1,0.5,1.0,5.0,10.0 --seeds 11,22,33 --corruptions clean,uniform_chi_square_shift,allele_flip,stat_perturbation,maf_stat_mismatch,row_swap --fixed-thresholds 0.10,0.20,0.30 --T 100 --chi-square-shift-factor 1.30 --re-mode proxy
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/run_1000g_scaling.py --output outputs/1000g_stre_medium --snp-counts 5000,10000,20000,50000 --epsilons 0.1,1.0,5.0 --seeds 11,22,33 --corruptions clean,uniform_chi_square_shift,allele_flip,stat_perturbation,maf_stat_mismatch,row_swap --T 100 --chi-square-shift-factor 1.30 --re-mode proxy
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/make_1000g_paper_revision_outputs.py --output outputs/1000g_stre_medium
```

## Limitations

- 1000 Genomes phenotype is simulated or pseudo-labeled, not a disease phenotype.
- The experiment validates STRE on real genotype structure, not clinical disease discovery.
- Row swaps are harder when the swapped SNP remains statistically plausible.
- Stage 3 uses proxy RE in this run.
- Summary-stat QC comparison is complementary; no DENTIST, CheckSumStats, or MungeSumstats detection rates are claimed unless those tools are actually run.
