#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
qc_dir <- ifelse(length(args) >= 1, args[[1]], "outputs/1000g_stre_medium/qc_comparison")
ld_reference <- ifelse(length(args) >= 2, args[[2]], "")
lib_dir <- file.path(qc_dir, "r_libs")
if (dir.exists(lib_dir)) {
  .libPaths(c(normalizePath(lib_dir, mustWork = FALSE), .libPaths()))
}

exports_dir <- file.path(qc_dir, "exports")
tool_root <- file.path(qc_dir, "tool_outputs")
log_dir <- file.path(qc_dir, "logs")
metrics_dir <- file.path(qc_dir, "metrics")
dir.create(tool_root, recursive = TRUE, showWarnings = FALSE)
dir.create(log_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(metrics_dir, recursive = TRUE, showWarnings = FALSE)

conditions <- c("clean", "chisq_shift", "allele_flip", "maf_stat_mismatch", "row_swap", "statistic_perturbation")
status <- data.frame(
  tool = character(),
  condition = character(),
  status = character(),
  input_file = character(),
  output_dir = character(),
  command = character(),
  runtime_seconds = numeric(),
  failure_reason = character(),
  stringsAsFactors = FALSE
)

record <- function(tool, condition, state, input, out, command, runtime, reason) {
  status <<- rbind(status, data.frame(
    tool = tool,
    condition = condition,
    status = state,
    input_file = input,
    output_dir = out,
    command = command,
    runtime_seconds = runtime,
    failure_reason = reason,
    stringsAsFactors = FALSE
  ))
}

run_mungesumstats <- function(condition, input, out_dir) {
  command <- sprintf("MungeSumstats::format_sumstats(path='%s', ref_genome='GRCh37')", input)
  if (!requireNamespace("MungeSumstats", quietly = TRUE)) {
    record("MungeSumstats", condition, "export_only_missing_package", input, out_dir, command, NA_real_, "MungeSumstats is not installed.")
    return()
  }
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  start <- proc.time()[["elapsed"]]
  ok <- tryCatch({
    MungeSumstats::format_sumstats(
      path = input,
      ref_genome = "GRCh37",
      return_data = FALSE,
      save_path = file.path(out_dir, "munged_sumstats.tsv.gz"),
      force_new = TRUE
    )
    TRUE
  }, error = function(e) {
    writeLines(conditionMessage(e), file.path(out_dir, "error.txt"))
    FALSE
  })
  runtime <- proc.time()[["elapsed"]] - start
  record("MungeSumstats", condition, ifelse(ok, "completed", "failed"), input, out_dir, command, runtime, ifelse(ok, "", "See error.txt."))
}

run_checksumstats <- function(condition, input, out_dir) {
  command <- sprintf("CheckSumStats::<detected entry point>('%s')", input)
  if (!requireNamespace("CheckSumStats", quietly = TRUE)) {
    record("CheckSumStats", condition, "export_only_missing_package", input, out_dir, command, NA_real_, "CheckSumStats is not installed.")
    return()
  }
  if (!requireNamespace("data.table", quietly = TRUE)) {
    record("CheckSumStats", condition, "failed", input, out_dir, command, NA_real_, "data.table is required but not installed.")
    return()
  }
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  start <- proc.time()[["elapsed"]]
  ok <- tryCatch({
    sumstats <- data.table::fread(input)
    exports <- getNamespaceExports("CheckSumStats")
    if ("check_sumstats" %in% exports) {
      result <- CheckSumStats::check_sumstats(sumstats)
    } else if ("checkSumStats" %in% exports) {
      result <- CheckSumStats::checkSumStats(sumstats)
    } else {
      stop("Could not find a known CheckSumStats entry point.")
    }
    data.table::fwrite(as.data.frame(result), file.path(out_dir, "checksumstats_report.tsv"), sep = "\t")
    TRUE
  }, error = function(e) {
    writeLines(conditionMessage(e), file.path(out_dir, "error.txt"))
    FALSE
  })
  runtime <- proc.time()[["elapsed"]] - start
  record("CheckSumStats", condition, ifelse(ok, "completed", "failed"), input, out_dir, command, runtime, ifelse(ok, "", "See error.txt."))
}

run_dentist <- function(condition, input, out_dir) {
  cojo_input <- file.path(exports_dir, "dentist_cojo", paste0(condition, ".dentist_cojo.tsv.gz"))
  command <- sprintf("DENTIST --gwas-summary %s --bfile <plink_ld_reference_prefix> --out %s --freq", cojo_input, file.path(out_dir, condition))
  dentist_bin <- Sys.which("DENTIST")
  if (!nzchar(dentist_bin)) {
    record("DENTIST", condition, "export_only_missing_binary", cojo_input, out_dir, command, NA_real_, "DENTIST command-line binary is not available on PATH.")
    return()
  }
  if (!nzchar(ld_reference)) {
    record("DENTIST", condition, "export_only_missing_ld_reference", cojo_input, out_dir, command, NA_real_, "No DENTIST PLINK LD reference prefix was provided.")
    return()
  }
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  start <- proc.time()[["elapsed"]]
  ok <- tryCatch({
    system2(dentist_bin, args = c("--gwas-summary", cojo_input, "--bfile", ld_reference, "--out", file.path(out_dir, condition), "--freq"), stdout = file.path(out_dir, "stdout.log"), stderr = file.path(out_dir, "stderr.log"))
    TRUE
  }, error = function(e) {
    writeLines(conditionMessage(e), file.path(out_dir, "error.txt"))
    FALSE
  })
  runtime <- proc.time()[["elapsed"]] - start
  record("DENTIST", condition, ifelse(ok, "completed", "failed"), cojo_input, out_dir, command, runtime, ifelse(ok, "", "See error.txt."))
}

for (condition in conditions) {
  input <- file.path(exports_dir, paste0(condition, ".sumstats.tsv.gz"))
  run_mungesumstats(condition, input, file.path(tool_root, "mungesumstats", condition))
  run_checksumstats(condition, input, file.path(tool_root, "checksumsstats", condition))
  run_dentist(condition, input, file.path(tool_root, "dentist", condition))
}

write.csv(status, file.path(metrics_dir, "qc_tool_status.csv"), row.names = FALSE)
print(status)
