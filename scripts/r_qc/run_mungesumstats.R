#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: run_mungesumstats.R <input.tsv.gz> <output_dir> [ref_genome]", call. = FALSE)
}

input <- args[[1]]
output_dir <- args[[2]]
ref_genome <- ifelse(length(args) >= 3, args[[3]], "GRCh37")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

if (!requireNamespace("MungeSumstats", quietly = TRUE)) {
  stop("MungeSumstats is not installed. Install it with BiocManager before running this script.", call. = FALSE)
}

MungeSumstats::format_sumstats(
  path = input,
  ref_genome = ref_genome,
  return_data = FALSE,
  save_path = file.path(output_dir, "munged_sumstats.tsv.gz"),
  force_new = TRUE
)
