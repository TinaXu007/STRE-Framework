#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
qc_dir <- ifelse(length(args) >= 1, args[[1]], "outputs/1000g_stre_medium/qc_comparison")
lib_dir <- file.path(qc_dir, "r_libs")
log_dir <- file.path(qc_dir, "logs")
dir.create(lib_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(log_dir, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(normalizePath(lib_dir, mustWork = FALSE), .libPaths()))

log_path <- file.path(log_dir, "install_qc_tools.log")
log_con <- file(log_path, open = "wt")
sink(log_con, split = TRUE)
sink(log_con, type = "message")
on.exit({
  sink(type = "message")
  sink()
  close(log_con)
}, add = TRUE)

status <- data.frame(
  tool = character(),
  install_attempted = logical(),
  install_status = character(),
  install_command = character(),
  notes = character(),
  stringsAsFactors = FALSE
)

record <- function(tool, attempted, state, command, notes) {
  status <<- rbind(status, data.frame(
    tool = tool,
    install_attempted = attempted,
    install_status = state,
    install_command = command,
    notes = notes,
    stringsAsFactors = FALSE
  ))
}

try_install_cran <- function(pkg) {
  command <- sprintf("install.packages('%s', repos='https://cloud.r-project.org', lib='%s')", pkg, lib_dir)
  cat("\n==", pkg, "CRAN install attempt ==\n")
  ok <- tryCatch({
    suppressWarnings(install.packages(pkg, repos = "https://cloud.r-project.org", lib = lib_dir, quiet = FALSE))
    requireNamespace(pkg, quietly = TRUE)
  }, error = function(e) {
    cat("ERROR:", conditionMessage(e), "\n")
    FALSE
  })
  record(pkg, TRUE, ifelse(ok, "installed", "failed"), command, ifelse(ok, "", "See install_qc_tools.log."))
  ok
}

cat("R version:", R.version.string, "\n")
cat("Library path:", lib_dir, "\n")

if (!requireNamespace("BiocManager", quietly = TRUE)) {
  try_install_cran("BiocManager")
} else {
  record("BiocManager", FALSE, "already_installed", "requireNamespace('BiocManager')", "")
}

if (requireNamespace("BiocManager", quietly = TRUE)) {
  command <- "BiocManager::install('MungeSumstats', ask=FALSE, update=FALSE)"
  cat("\n== MungeSumstats Bioconductor install attempt ==\n")
  ok <- tryCatch({
    BiocManager::install("MungeSumstats", ask = FALSE, update = FALSE, lib = lib_dir)
    requireNamespace("MungeSumstats", quietly = TRUE)
  }, error = function(e) {
    cat("ERROR:", conditionMessage(e), "\n")
    FALSE
  })
  record("MungeSumstats", TRUE, ifelse(ok, "installed", "failed"), command, ifelse(ok, "", "Bioconductor install failed; see log."))
} else {
  record("MungeSumstats", FALSE, "not_attempted", "BiocManager::install('MungeSumstats')", "BiocManager unavailable.")
}

try_install_cran("CheckSumStats")

dentist_path <- Sys.which("DENTIST")
if (nzchar(dentist_path)) {
  record("DENTIST", FALSE, "binary_available", "Sys.which('DENTIST')", dentist_path)
} else {
  record(
    "DENTIST",
    FALSE,
    "missing_binary",
    "Sys.which('DENTIST')",
    "DENTIST is a command-line tool; install the binary from the project distribution and place it on PATH."
  )
}

write.csv(status, file.path(log_dir, "install_qc_tools_status.csv"), row.names = FALSE)
cat("\nFinal package status:\n")
for (pkg in c("MungeSumstats", "CheckSumStats")) {
  cat(pkg, ifelse(requireNamespace(pkg, quietly = TRUE), "installed", "missing"), "\n")
}
cat("DENTIST", ifelse(nzchar(Sys.which("DENTIST")), "binary_available", "missing_binary"), "\n")
