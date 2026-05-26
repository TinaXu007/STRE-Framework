# 1000 Genomes STRE Benchmark

We evaluate full STRE on real individual-level genotype matrices from 1000 Genomes Phase 3 using controlled binary-trait benchmarks. Population-label and simulated phenotypes are used only to create case/control association settings; the experiment evaluates STRE's validation behavior on real genotype structure, not disease discovery.

Input matrix: `data/1000g/processed/1000g_chr22_500ind_5000snp_seed42.genotypes.npy`

Phenotype mode: `simulated`

Individuals: 500
Cases: 242
Controls: 258
SNPs: 5000
Reported SNPs: 100

Mean corrupted-run recall: 0.750
Mean corrupted-run precision: 1.000
Mean clean-run false positive rate: 0.000

Metrics: `metrics/1000g_stre_metrics.csv`
Figures: `figures/`

Important framing: this is not a real disease GWAS and does not support clinical trait-association claims. It is a real-genotype benchmark for STRE validation behavior under controlled pseudo-phenotype and reporting-error settings.
