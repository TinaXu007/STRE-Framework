#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: run_checksummstats.R <input.tsv.gz> <output_dir>", call. = FALSE)
}

input <- args[[1]]
output_dir <- args[[2]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

if (!requireNamespace("CheckSumStats", quietly = TRUE)) {
  stop("CheckSumStats is not installed. Install it before running this script.", call. = FALSE)
}
if (!requireNamespace("data.table", quietly = TRUE)) {
  stop("data.table is required to read/write TSV files.", call. = FALSE)
}

sumstats <- data.table::fread(input)
exports <- getNamespaceExports("CheckSumStats")
if ("check_sumstats" %in% exports) {
  result <- CheckSumStats::check_sumstats(sumstats)
} else if ("checkSumStats" %in% exports) {
  result <- CheckSumStats::checkSumStats(sumstats)
} else {
  stop("Could not find a known CheckSumStats entry point in the installed package.", call. = FALSE)
}
data.table::fwrite(as.data.frame(result), file.path(output_dir, "checksummstats_report.tsv"), sep = "\t")
