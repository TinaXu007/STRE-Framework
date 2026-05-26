Manuscript-ready summary

We evaluate full STRE on real individual-level genotype matrices from 1000 Genomes Phase 3 using controlled binary-trait benchmarks. Population-label and simulated phenotypes are used only to create case/control association settings; the experiment evaluates STRE's validation behavior on real genotype structure, not disease discovery.

In a chr22 pilot using 500 individuals and 5,000 biallelic SNPs, we generated a simulated binary phenotype on real genotype data and selected 200 reported SNPs by a genome-wide threshold with top-k fallback. Across epsilons 0.1, 0.5, 1.0, and 5.0, T values 100 and 500, and three random seeds, STRE achieved mean corrupted-run recall of 0.784, mean corrupted-run precision of 0.978, and mean clean false positive rate of 0.001. SNP retention averaged 0.987, and the Grey set averaged 0.382 of reported SNPs. Detection was strongest for uniform chi-square shifts and allele flips, high for statistic perturbation and MAF/statistic mismatch, and weaker for row swaps when swapped rows had similar association profiles.

These results should be reported as a controlled real-genotype validation benchmark, not as evidence for real disease or clinical trait associations.
