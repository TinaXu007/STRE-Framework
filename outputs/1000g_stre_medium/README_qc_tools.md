# Summary-Statistic QC Tool Exports

QC comparison export is prepared, but tool execution was not completed in this run.

R was detected via `Rscript`, but the required packages were not available in this local environment:

```text
         tool        execution_status
MungeSumstats not_run_missing_package
CheckSumStats not_run_missing_package
      DENTIST not_run_missing_package
```

Exported files live under:

- `qc_exports/mungesumstats/`
- `qc_exports/checksumstats/`
- `qc_exports/dentist/`

The exported conditions are clean, uniform chi-square shift, allele flip, and MAF/stat mismatch using the epsilon=1.0, seed=11 representative files where applicable.

Example commands to run after installing the corresponding tools:

```r
# MungeSumstats example; exact arguments may depend on the installed package version.
MungeSumstats::format_sumstats(
  path = "outputs/1000g_stre_medium/qc_exports/mungesumstats/uniform_chi_square_shift.mungesumstats.tsv.gz",
  ref_genome = "GRCh37"
)

# CheckSumStats and DENTIST workflows require their package/tool-specific reference inputs.
# Use the files in qc_exports/checksumstats/ and qc_exports/dentist/ as the STRE benchmark inputs.
```

No QC-tool detection rates are reported here because the tools were not executed. Do not fabricate or overclaim QC-tool comparison results from these exports alone.
