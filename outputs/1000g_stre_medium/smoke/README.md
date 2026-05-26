# 1000 Genomes STRE Benchmark

We evaluate full STRE on real individual-level genotype matrices from 1000 Genomes Phase 3 using controlled binary-trait benchmarks. Population-label and simulated phenotypes are used only to create case/control association settings; the experiment evaluates STRE's validation behavior on real genotype structure, not disease discovery.

Input matrix: `data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.genotypes.npy`

Phenotype mode: `simulated`

Individuals: 2504
Cases: 1268
Controls: 1236
SNPs: 50000
Reported SNPs: 2344

Mean corrupted-run recall: 0.575
Mean corrupted-run precision: 1.000
Mean clean-run false positive rate: 0.000

Metrics: `metrics/1000g_stre_metrics.csv`
Figures: `figures/`

Important framing: this is not a real disease GWAS and does not support clinical trait-association claims. It is a real-genotype benchmark for STRE validation behavior under controlled pseudo-phenotype and reporting-error settings.
