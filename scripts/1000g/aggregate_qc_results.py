#!/usr/bin/env python3
"""Aggregate STRE and external QC-tool results for the 1000G comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


CONDITION_TO_STRE = {
    "clean": "clean",
    "chisq_shift": "uniform_chi_square_shift",
    "allele_flip": "allele_flip",
    "maf_stat_mismatch": "maf_stat_mismatch",
    "row_swap": "row_swap",
    "statistic_perturbation": "stat_perturbation",
}

DISPLAY_CONDITIONS = {
    "clean": "Clean",
    "chisq_shift": "Uniform chi-square shift",
    "allele_flip": "Allele flip",
    "maf_stat_mismatch": "MAF/stat mismatch",
    "row_swap": "Row swap",
    "statistic_perturbation": "Statistic perturbation",
}


def confusion(truth: pd.Series, flagged: pd.Series) -> dict:
    truth = truth.astype(bool)
    flagged = flagged.astype(bool)
    tp = int((truth & flagged).sum())
    fp = int((~truth & flagged).sum())
    tn = int((~truth & ~flagged).sum())
    fn = int((truth & ~flagged).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    fnr = fn / (tp + fn) if tp + fn else np.nan
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "fnr": fnr,
    }


def representative_stre(metrics_path: Path) -> pd.DataFrame:
    metrics = pd.read_csv(metrics_path)
    rows = []
    for condition, corruption in CONDITION_TO_STRE.items():
        row = metrics[
            (metrics["corruption_type"] == corruption)
            & np.isclose(metrics["epsilon"], 1.0)
            & (metrics["seed"] == 11)
            & (metrics["T"] == 100)
        ]
        if row.empty:
            raise RuntimeError(f"Missing representative STRE row for {condition}/{corruption}")
        item = row.iloc[0]
        precision = item["precision"] if condition != "clean" else np.nan
        recall = item["recall"] if condition != "clean" else np.nan
        rows.append(
            {
                "method": "STRE",
                "condition": condition,
                "condition_label": DISPLAY_CONDITIONS[condition],
                "n_snps_evaluated": int(item["reported_snps"]),
                "n_corrupted_snps": int(item["corrupted_snp_count"]),
                "n_flagged_snps": int(item["final_flag_count"]),
                "tp": int(item["tp"]),
                "fp": int(item["fp"]),
                "tn": int(item["tn"]),
                "fn": int(item["fn"]),
                "precision": precision,
                "recall": recall,
                "fpr": item["fpr"],
                "fnr": item["fnr"] if condition != "clean" else np.nan,
                "runtime_seconds": item["runtime_total_seconds"],
                "tool_status": "completed",
                "failure_reason": "",
                "flag_mapping": "final_flag from STRE Stage 2 direct checks plus Stage 3 proxy RE over Grey SNPs",
            }
        )
    return pd.DataFrame(rows)


def unavailable_tool_rows(qc_dir: Path, status: pd.DataFrame, method: str) -> pd.DataFrame:
    rows = []
    for condition in CONDITION_TO_STRE:
        truth_path = qc_dir / "ground_truth" / f"{condition}.ground_truth.tsv"
        truth = pd.read_csv(truth_path, sep="\t")
        tool_rows = status[(status["tool"] == method) & (status["condition"] == condition)]
        if len(tool_rows):
            state = tool_rows.iloc[0]["status"]
            reason = tool_rows.iloc[0]["failure_reason"]
            runtime = tool_rows.iloc[0]["runtime_seconds"]
        else:
            state = "export_only_not_run"
            reason = "No status row emitted by R runner."
            runtime = np.nan
        rows.append(
            {
                "method": method,
                "condition": condition,
                "condition_label": DISPLAY_CONDITIONS[condition],
                "n_snps_evaluated": int(len(truth)),
                "n_corrupted_snps": int(truth["is_corrupted"].sum()),
                "n_flagged_snps": np.nan,
                "tp": np.nan,
                "fp": np.nan,
                "tn": np.nan,
                "fn": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "fpr": np.nan,
                "fnr": np.nan,
                "runtime_seconds": runtime,
                "tool_status": state,
                "failure_reason": reason,
                "flag_mapping": "Not computed because the tool did not complete.",
            }
        )
    return pd.DataFrame(rows)


def detection_matrix(comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in comparison.groupby("method", sort=False):
        def value(condition: str, column: str) -> float:
            sub = group[group["condition"] == condition]
            if sub.empty:
                return np.nan
            return sub.iloc[0][column]

        rows.append(
            {
                "method": method,
                "clean_fpr": value("clean", "fpr"),
                "uniform_chi_square_shift_recall": value("chisq_shift", "recall"),
                "allele_flip_recall": value("allele_flip", "recall"),
                "maf_stat_mismatch_recall": value("maf_stat_mismatch", "recall"),
                "row_swap_recall": value("row_swap", "recall"),
                "statistic_perturbation_recall": value("statistic_perturbation", "recall"),
                "mean_runtime_seconds": group["runtime_seconds"].mean(skipna=True),
                "tool_status_summary": "; ".join(sorted(set(str(x) for x in group["tool_status"]))),
            }
        )
    return pd.DataFrame(rows)


def write_readme(qc: Path, comparison: pd.DataFrame, matrix: pd.DataFrame) -> None:
    status_path = qc / "metrics/qc_tool_status.csv"
    install_path = qc / "logs/install_qc_tools_status.csv"
    status = pd.read_csv(status_path) if status_path.exists() else pd.DataFrame()
    install = pd.read_csv(install_path) if install_path.exists() else pd.DataFrame()
    completed = comparison.groupby("method")["tool_status"].apply(lambda x: "; ".join(sorted(set(str(v) for v in x)))).reset_index()
    stre = matrix[matrix["method"] == "STRE"].iloc[0]

    install_table = install.to_string(index=False) if len(install) else "No install status CSV was found."
    status_table = completed.to_string(index=False)
    results_paragraph = (
        "In the representative epsilon=1.0, seed=11, T=100 comparison, STRE completed on all clean and corrupted "
        f"summary-statistic files with clean FPR {stre['clean_fpr']:.3f}, recall {stre['uniform_chi_square_shift_recall']:.3f} "
        "for uniform chi-square shift, recall "
        f"{stre['allele_flip_recall']:.3f} for allele flip, {stre['maf_stat_mismatch_recall']:.3f} for MAF/stat mismatch, "
        f"and {stre['row_swap_recall']:.3f} for row swap. MungeSumstats, CheckSumStats, and DENTIST-compatible inputs "
        "were exported, but the external QC tools were not executed successfully in this run."
    )
    discussion_paragraph = (
        "STRE and summary-statistic QC tools should be interpreted as complementary. STRE is strongest on errors that induce "
        "disagreement with DP-reproduced cohort evidence or MAF/statistic inconsistency, while summary-statistic QC tools are "
        "useful for allele, formatting, reference-frequency, and LD-consistency checks. STRE should be deployed alongside, "
        "not instead of, existing GWAS summary-statistic QC tools."
    )
    export_only = (
        "We prepared QC-tool-compatible exports for DENTIST/CheckSumStats/MungeSumstats, but tool execution was not completed "
        "because MungeSumstats and CheckSumStats were not available as loadable R packages, and the DENTIST command-line binary "
        "and PLINK LD reference were not available in this environment. These exports support "
        "reproducibility and future comparison, but we do not report detection metrics for tools that were not successfully run."
    )

    readme = f"""# STRE vs Summary-Statistic QC Tools

This comparison uses the same 1000 Genomes Phase 3 chr22 clean and corrupted reported GWAS summary-statistic files as the STRE medium benchmark. The phenotype is simulated only to create a controlled case/control association setting; this is not a disease-discovery experiment.

Correct claim: STRE is complementary to summary-statistic QC tools, not a replacement. STRE detects errors that create disagreement with DP-reproduced cohort evidence or MAF/statistic inconsistency, while summary-statistic QC tools detect formatting, allele, frequency, and LD-based inconsistencies.

## Inputs

Representative condition for STRE metrics: epsilon=1.0, seed=11, T=100.

Exported files:

- `exports/clean.sumstats.tsv.gz`
- `exports/chisq_shift.sumstats.tsv.gz`
- `exports/allele_flip.sumstats.tsv.gz`
- `exports/maf_stat_mismatch.sumstats.tsv.gz`
- `exports/row_swap.sumstats.tsv.gz`
- `exports/statistic_perturbation.sumstats.tsv.gz`
- `exports/reference_af.tsv.gz`
- `exports/dentist_cojo/*.dentist_cojo.tsv.gz`

Ground-truth corrupted SNP lists are in `ground_truth/`.

## Corruption Definitions

- Clean: no injected corruption.
- Uniform chi-square shift: selected SNP chi-square statistics are multiplied by the configured shift factor and p-values are recomputed.
- Allele flip: selected SNP effect and other alleles are swapped; beta/OR/EAF are updated consistently with the flip.
- MAF/stat mismatch: selected SNP EAF/MAF values are replaced from another SNP while statistics are kept.
- Row swap: selected statistic columns are randomly swapped within the reported set R.
- Statistic perturbation: selected test statistics are multiplied by random factors and p-values are recomputed.

## Tool Versions and Status

R version was checked with `Rscript`. Package installation was attempted into `qc_comparison/r_libs`.

Install status:

```text
{install_table}
```

Tool completion status:

```text
{status_table}
```

## Commands Run

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/export_qc_sumstats.py --medium-output outputs/1000g_stre_medium --qc-output outputs/1000g_stre_medium/qc_comparison
Rscript scripts/1000g/install_qc_tools.R outputs/1000g_stre_medium/qc_comparison
Rscript scripts/1000g/run_qc_tools.R outputs/1000g_stre_medium/qc_comparison
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/aggregate_qc_results.py --medium-output outputs/1000g_stre_medium --qc-output outputs/1000g_stre_medium/qc_comparison
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/plot_qc_comparison.py --qc-output outputs/1000g_stre_medium/qc_comparison
```

## Metrics and Thresholds

STRE flags use the existing final STRE flag: Stage 2 direct consistency checks plus Stage 3 proxy RE over Grey SNPs. Clean precision/recall are undefined and are not reported; clean FPR and clean false flags are used instead.

For third-party QC tools, no binary flag threshold was applied because the tools did not successfully run. If tools are installed later, the aggregation should map each tool's warning or failure categories to binary flags and document that mapping.

## Detection Matrix

See `metrics/qc_detection_matrix.csv` and `figures/qc_detection_matrix.pdf`.

## Results Paragraph

{results_paragraph}

## Discussion Paragraph

{discussion_paragraph}

## Export-Only Statement

{export_only}

## Limitations

- Third-party QC detection rates are not reported unless the tool completed.
- DENTIST requires an LD reference in the correct format; no LD-reference run completed here.
- DENTIST is treated as an external command-line tool, not an R package, in the execution wrapper.
- CheckSumStats and MungeSumstats package APIs may vary by installed version.
- This experiment evaluates validation behavior on real genotype structure, not clinical disease discovery.
"""
    (qc / "README.md").write_text(readme, encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--medium-output", default="outputs/1000g_stre_medium")
    p.add_argument("--qc-output", default="outputs/1000g_stre_medium/qc_comparison")
    return p


def main() -> int:
    args = parser().parse_args()
    medium = Path(args.medium_output)
    qc = Path(args.qc_output)
    metrics_dir = qc / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    stre = representative_stre(medium / "metrics/1000g_stre_metrics.csv")
    status_path = metrics_dir / "qc_tool_status.csv"
    if status_path.exists():
        status = pd.read_csv(status_path)
    else:
        status = pd.DataFrame(columns=["tool", "condition", "status", "runtime_seconds", "failure_reason"])

    frames = [stre]
    for method in ["MungeSumstats", "CheckSumStats", "DENTIST"]:
        frames.append(unavailable_tool_rows(qc, status, method))
    comparison = pd.concat(frames, ignore_index=True)
    comparison_path = metrics_dir / "qc_tool_comparison.csv"
    matrix_path = metrics_dir / "qc_detection_matrix.csv"
    comparison.to_csv(comparison_path, index=False)
    matrix = detection_matrix(comparison)
    matrix.to_csv(matrix_path, index=False)
    write_readme(qc, comparison, matrix)

    summary = {
        "representative_stre_condition": "epsilon=1.0, seed=11, T=100",
        "conditions": DISPLAY_CONDITIONS,
        "comparison_csv": str(comparison_path),
        "detection_matrix_csv": str(matrix_path),
    }
    (metrics_dir / "qc_comparison_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {comparison_path}")
    print(f"Wrote {matrix_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
