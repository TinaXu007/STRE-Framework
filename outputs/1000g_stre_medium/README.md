# 1000 Genomes Phase 3 STRE Medium Benchmark

We evaluate full STRE on real individual-level genotype matrices from 1000 Genomes Phase 3 using controlled binary-trait benchmarks. Population-label and simulated phenotypes are used only to create case/control association settings; the experiment evaluates STRE's validation behavior on real genotype structure, not disease discovery.

This is not a disease GWAS and does not support clinical diabetes, cancer, or trait-association claims.

## Dataset and Preprocessing

- Dataset: 1000 Genomes Phase 3 GRCh37 VCF.
- Chromosome(s): chr22.
- Individuals after QC: 2504.
- SNPs after QC: 50000.
- Source VCF: `data/1000g/raw/ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz`.
- Source panel: `data/1000g/raw/integrated_call_samples_v3.20130502.ALL.panel`.
- SNP missingness threshold: 0.02.
- Individual missingness threshold: 0.05.
- MAF threshold: 0.01.
- Genotype encoding: 0/1/2 minor-allele counts.
- Input support: the original repository did not directly support 1000 Genomes VCF/PLINK input; this run uses the new VCF conversion path in `src/real_genotype/kgp.py` and `scripts/1000g/prepare_1000g_chr22.py`.

## Phenotype and Baseline GWAS

- Phenotype construction: simulated binary phenotype on real genotypes.
- Cases / controls: 1268 / 1236.
- Simulated causal SNPs: 20.
- Baseline reported set R: 2344 SNPs.
- Selection rule: paper alpha threshold first; if too few pass, top-k fallback. In this run, the reported set exceeded top-k because enough SNPs passed alpha.

## Main Results

- Clean-data FPR: 0.0000; clean false flags: 0 total across clean rows.
- Corrupted-run precision: 1.0000.
- Corrupted-run recall: 0.8741.
- Corrupted-run FPR: 0.0000.
- SNP retention: 0.9963 overall; 0.9948 across epsilon <= 1.
- Mean Grey-set percentage: 0.5222; mean Trusted percentage: 0.4051.
- Strongest detected error types: Allele flip, Chi-square shift.
- Weakest detected error type: Row swap with mean recall 0.6168.
- Stage 3 mode: proxy RE (`re_mode=proxy`), not exact REGenOV.

## Interpretation

STRE produced zero clean false flags in this run, supporting its use as a conservative verification tool on real genotype structure. Uniform chi-square shifts and allele flips were detected with near-perfect recall, while statistic perturbation and MAF/statistic mismatch remained high. Row swaps were harder because swapping rows inside the reported set can leave SNPs statistically plausible when MAF/statistic profiles are similar.

## Manuscript-Ready Paragraph

On 1000 Genomes Phase 3 real-genotype benchmarks, STRE achieved high precision and near-zero false positives while preserving high SNP retention across the strong-privacy regime. The method detected systematic chi-square shifts and allele flips with near-perfect recall, and detected statistic perturbations and MAF/statistic mismatches with good recall. Row-swap errors were harder when swapped SNPs remained statistically plausible, highlighting that STRE detects statistical and structural inconsistency rather than serving as a cryptographic file-integrity checker.

## Limitations

- 1000 Genomes phenotype is simulated, not a disease phenotype.
- This experiment validates STRE behavior on real genotype structure, not clinical disease discovery.
- Row-swap detection is limited when swapped rows remain statistically plausible.
- Stage 3 uses proxy RE in this run; exact REGenOV-all is reported only as a future stronger validation mode unless the exact RE backend is available.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/prepare_1000g_chr22.py --download --max-individuals 0 --max-snps 50000 --seed 42
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/run_1000g_stre.py --genotype-matrix data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.genotypes.npy --variants data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.variants.tsv --samples data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.samples.tsv --out outputs/1000g_stre_medium --phenotype-mode simulated --epsilons 0.01,0.05,0.1,0.5,1.0,5.0,10.0 --T 100,500 --seeds 11,22,33 --corruptions clean,uniform_chi_square_shift,allele_flip,stat_perturbation,maf_stat_mismatch,row_swap --top-k 500 --min-reported 50 --chi-square-shift-factor 1.30 --re-mode proxy --run-mia
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/postprocess_1000g_stre_medium.py --output outputs/1000g_stre_medium
```

## Outputs

- Raw metrics: `metrics/1000g_stre_metrics.csv`
- By error type: `metrics/1000g_stre_by_error_type.csv`
- By epsilon: `metrics/1000g_stre_by_epsilon.csv`
- By T: `metrics/1000g_stre_by_T.csv`
- Runtime by stage: `metrics/1000g_stre_runtime_by_stage.csv`
- Ablation table: `metrics/1000g_stre_ablation.csv`
- Figures: `figures/fig1_precision_recall_by_error_type.png` through `figures/fig6_recall_by_error_and_epsilon.png`
- Full run metadata: `run_metadata.json` (total script runtime 33.6211665419396 seconds)
