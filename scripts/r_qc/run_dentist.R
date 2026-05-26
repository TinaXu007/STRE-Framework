#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("Usage: run_dentist.R <input.tsv.gz> <ld_reference_prefix> <output_dir>", call. = FALSE)
}

input <- args[[1]]
ld_reference <- args[[2]]
output_dir <- args[[3]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

dentist_bin <- Sys.which("DENTIST")
if (!nzchar(dentist_bin)) {
  stop("DENTIST command-line binary is not available on PATH.", call. = FALSE)
}

out_prefix <- file.path(output_dir, "dentist")
status <- system2(
  dentist_bin,
  args = c("--gwas-summary", input, "--bfile", ld_reference, "--out", out_prefix, "--freq"),
  stdout = file.path(output_dir, "stdout.log"),
  stderr = file.path(output_dir, "stderr.log")
)
if (!identical(status, 0L)) {
  stop(sprintf("DENTIST exited with status %s; see stdout.log/stderr.log.", status), call. = FALSE)
}
