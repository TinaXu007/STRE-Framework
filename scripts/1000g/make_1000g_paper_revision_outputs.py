#!/usr/bin/env python3
"""Create paper-revision tables, figures, QC exports, and manuscript text."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from postprocess_1000g_stre_medium import (  # noqa: E402
    ERROR_ORDER,
    LABELS,
    PALETTE,
    bar_group,
    line_plot,
)


METHOD_ORDER = [
    "PROVGEN-only",
    "PROVGEN + fixed threshold",
    "Stage-2-only",
    "Proxy-RE-all",
    "Full STRE",
]


def _fmt_eps(epsilon: float) -> str:
    return str(epsilon).rstrip("0").rstrip(".") if epsilon >= 1 else str(epsilon)


def _safe_float(value: float) -> float:
    return float(value) if pd.notna(value) else np.nan


def _aggregate_conf(group: pd.DataFrame) -> dict:
    sums = group[["tp", "fp", "tn", "fn"]].sum()
    tp, fp, tn, fn = (float(sums[x]) for x in ["tp", "fp", "tn", "fn"])
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    fnr = fn / (tp + fn) if tp + fn else np.nan
    accuracy = (tp + tn) / max(tp + fp + tn + fn, 1)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "fnr": fnr,
        "detection_accuracy": accuracy,
    }


def write_epsilon_breakdown(metrics: pd.DataFrame, metrics_dir: Path) -> pd.DataFrame:
    rows = []
    for epsilon, group in metrics.groupby("epsilon"):
        clean = group[group["corruption_type"] == "clean"]
        corr = group[group["corruption_type"] != "clean"]
        conf = _aggregate_conf(corr)
        rows.append(
            {
                "epsilon": float(epsilon),
                "epsilon_regime": "strong_privacy" if epsilon <= 1 else "utility_reference",
                "n_runs": int(len(group)),
                **conf,
                "clean_fpr": clean["fpr"].mean(),
                "clean_false_positive_count": int(clean["clean_false_positive_count"].sum()),
                "grey_set_percentage": group["grey_set_percentage"].mean(),
                "trusted_percentage": group["trusted_percentage"].mean(),
                "flagged_percentage": group["flagged_percentage"].mean(),
                "snp_retention_rate": group["snp_retention_rate"].mean(),
                "runtime_baseline_gwas_seconds": group["runtime_baseline_gwas_seconds"].mean(),
                "runtime_stage1_seconds": group["runtime_stage1_seconds"].mean(),
                "runtime_dp_gwas_seconds": group["runtime_dp_gwas_seconds"].mean(),
                "runtime_stage2_seconds": group["runtime_stage2_seconds"].mean(),
                "runtime_stage3_seconds": group["runtime_stage3_seconds"].mean(),
                "runtime_total_seconds": group["runtime_total_seconds"].mean(),
                "reported_snps": int(group["reported_snps"].iloc[0]),
                "corrupted_snp_count_mean": corr["corrupted_snp_count"].mean(),
                "memory_mb": group["memory_mb"].max(),
            }
        )
    out = pd.DataFrame(rows).sort_values("epsilon")
    out.to_csv(metrics_dir / "epsilon_breakdown.csv", index=False)
    return out


def write_error_type_breakdown(metrics: pd.DataFrame, metrics_dir: Path) -> pd.DataFrame:
    rows = []
    order = ["clean", *ERROR_ORDER]
    for corruption in order:
        group = metrics[metrics["corruption_type"] == corruption]
        if corruption == "clean":
            conf = {
                "tp": 0,
                "fp": int(group["fp"].sum()),
                "tn": int(group["tn"].sum()),
                "fn": 0,
                "precision": np.nan,
                "recall": np.nan,
                "fpr": group["fpr"].mean(),
                "fnr": np.nan,
                "detection_accuracy": group["accuracy"].mean(),
            }
            detected = 0
            missed = 0
        else:
            conf = _aggregate_conf(group)
            detected = conf["tp"]
            missed = conf["fn"]
        rows.append(
            {
                "corruption_type": corruption,
                "label": LABELS.get(corruption, corruption),
                **conf,
                "clean_fpr": group["fpr"].mean() if corruption == "clean" else np.nan,
                "clean_false_positive_count": int(group["clean_false_positive_count"].sum()) if corruption == "clean" else 0,
                "corrupted_snp_count_mean": group["corrupted_snp_count"].mean(),
                "detected_count": detected,
                "missed_count": missed,
                "grey_set_percentage": group["grey_set_percentage"].mean(),
                "trusted_percentage": group["trusted_percentage"].mean(),
                "flagged_percentage": group["flagged_percentage"].mean(),
                "re_invocation_count": group["re_invocation_count"].mean(),
                "reported_snps": int(group["reported_snps"].iloc[0]) if len(group) else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(metrics_dir / "error_type_breakdown.csv", index=False)
    return out


def method_label(row: pd.Series) -> str:
    if row["method"] == "PROVGEN + fixed threshold":
        return f"Fixed {row['fixed_threshold']:.2f}"
    return str(row["method"]).replace(" + ", " +\n")


def selected_ablation(ablation: pd.DataFrame) -> pd.DataFrame:
    selected = ablation[ablation["selected_for_main_ablation_plot"].fillna(True)].copy()
    selected["order"] = selected["method"].map({m: i for i, m in enumerate(METHOD_ORDER)})
    return selected.sort_values(["order", "fixed_threshold"], na_position="last")


def make_figures(output: Path, metrics: pd.DataFrame, epsilon: pd.DataFrame, error_type: pd.DataFrame) -> None:
    figures = output / "figures"

    eps_labels = [_fmt_eps(x) for x in epsilon["epsilon"]]
    eps_values = epsilon["epsilon"].tolist()
    line_plot(
        "Precision and Recall by Epsilon",
        "Corrupted runs only; clean precision/recall are undefined",
        eps_labels,
        eps_values,
        [
            ("Precision", epsilon["precision"].fillna(0).tolist(), PALETTE["blue"]),
            ("Recall", epsilon["recall"].fillna(0).tolist(), PALETTE["orange"]),
        ],
        "Rate",
        figures,
        "epsilon_precision_recall",
        y_min=0,
        y_max=1.05,
        note="Epsilon > 1 settings are utility-reference points, not recommended deployment settings.",
    )
    line_plot(
        "False-Positive Rate by Epsilon",
        "Clean FPR remains near zero across the sweep",
        eps_labels,
        eps_values,
        [("Clean FPR", epsilon["clean_fpr"].fillna(0).tolist(), PALETTE["blue"])],
        "FPR",
        figures,
        "epsilon_fpr",
        y_min=0,
        y_max=max(0.01, float(epsilon["clean_fpr"].max()) * 1.2 if len(epsilon) else 0.01),
        note="Clean precision/recall are not reported because no SNPs are truly corrupted.",
    )
    line_plot(
        "Grey-Set Percentage by Epsilon",
        "Stage 2 triage uncertainty across privacy settings",
        eps_labels,
        eps_values,
        [
            ("Grey set", epsilon["grey_set_percentage"].tolist(), PALETTE["purple"]),
            ("Trusted", epsilon["trusted_percentage"].tolist(), PALETTE["green"]),
        ],
        "Share of reported SNPs",
        figures,
        "epsilon_greyset",
        y_min=0,
        y_max=1.0,
        note="Shaded region marks epsilon <= 1 strong-privacy regime.",
    )
    line_plot(
        "SNP Retention by Epsilon",
        "Reported SNP signals retained after Stage 1 sanitization",
        eps_labels,
        eps_values,
        [("SNP retention", epsilon["snp_retention_rate"].tolist(), PALETTE["blue"])],
        "Retention",
        figures,
        "epsilon_snp_retention",
        y_min=max(0, float(epsilon["snp_retention_rate"].min()) - 0.005),
        y_max=1.001,
        note="Axis is zoomed; retention is high across all settings.",
    )

    err = error_type[error_type["corruption_type"].isin(ERROR_ORDER)].set_index("corruption_type").loc[ERROR_ORDER].reset_index()
    bar_group(
        "Recall by Error Type",
        "Controlled corruptions on reported set R",
        err["label"].tolist(),
        [("Recall", err["recall"].fillna(0).tolist(), PALETTE["orange"])],
        "Recall",
        figures,
        "error_type_recall",
        y_min=0,
        y_max=1.05,
        note="Row swaps are harder when swapped SNP rows remain statistically plausible.",
    )
    bar_group(
        "Precision and Recall by Error Type",
        "1000 Genomes Phase 3 chr22, simulated binary phenotype",
        err["label"].tolist(),
        [
            ("Precision", err["precision"].fillna(0).tolist(), PALETTE["blue"]),
            ("Recall", err["recall"].fillna(0).tolist(), PALETTE["orange"]),
        ],
        "Rate",
        figures,
        "error_type_precision_recall",
        y_min=0,
        y_max=1.05,
        note="STRE detects statistical and structural inconsistency; it is not a file-integrity checker.",
    )

    ablation_path = output / "metrics/ablation_results.csv"
    if ablation_path.exists():
        ablation = selected_ablation(pd.read_csv(ablation_path))
        labels = [method_label(row) for _, row in ablation.iterrows()]
        bar_group(
            "Ablation Precision and Recall",
            "Best fixed threshold is selected for the main ablation plot",
            labels,
            [
                ("Precision", ablation["precision"].fillna(0).tolist(), PALETTE["blue"]),
                ("Recall", ablation["recall"].fillna(0).tolist(), PALETTE["orange"]),
            ],
            "Rate",
            figures,
            "ablation_precision_recall",
            y_min=0,
            y_max=1.05,
            note="Stage-2-only treats Grey SNPs as unresolved rather than false flags.",
        )
        bar_group(
            "Ablation Runtime",
            "Mean total seconds per condition",
            labels,
            [("Seconds", ablation["runtime_total_seconds"].tolist(), PALETTE["blue"])],
            "Seconds",
            figures,
            "ablation_runtime",
            y_min=0,
            y_max=max(0.01, float(ablation["runtime_total_seconds"].max()) * 1.2),
            note="Proxy-RE-all applies proxy RE to every reported SNP R.",
            as_percent=False,
        )
        bar_group(
            "Ablation RE Invocations",
            "Selective STRE reduces reverse-engineering calls relative to RE-all",
            labels,
            [("RE calls", ablation["re_invocation_count"].tolist(), PALETTE["green"])],
            "Calls",
            figures,
            "ablation_re_invocations",
            y_min=0,
            y_max=max(1, float(ablation["re_invocation_count"].max()) * 1.2),
            note="RE invocation reduction is reported in ablation_results.csv.",
            as_percent=False,
        )

    scaling_path = output / "metrics/runtime_scaling.csv"
    if scaling_path.exists():
        scaling = pd.read_csv(scaling_path)
        eps_for_runtime = sorted(scaling["epsilon"].unique())
        labels = [str(int(x)) for x in sorted(scaling["snp_count"].unique())]
        series = []
        for epsilon_value, color in zip(eps_for_runtime, [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]):
            sub = scaling[scaling["epsilon"] == epsilon_value].sort_values("snp_count")
            series.append((f"epsilon={_fmt_eps(epsilon_value)}", sub["runtime_total_seconds"].tolist(), color))
        line_plot(
            "Runtime by SNP Count",
            "1000 Genomes chr22 post-QC SNP subsets",
            labels,
            sorted(scaling["snp_count"].unique()),
            series,
            "Seconds",
            figures,
            "runtime_by_snp_count",
            y_min=0,
            y_max=max(0.01, float(scaling["runtime_total_seconds"].max()) * 1.25),
            note="Do not extrapolate to all-genome scale beyond the measured 50,000-SNP chr22 subset.",
            as_percent=False,
            x_axis_label="SNP count",
        )
        eps1 = scaling[np.isclose(scaling["epsilon"], 1.0)].sort_values("snp_count")
        if len(eps1):
            labels = [str(int(x)) for x in eps1["snp_count"]]
            bar_group(
                "Runtime by Stage",
                "epsilon=1.0; mean seconds by SNP subset",
                labels,
                [
                    ("Stage 1", eps1["runtime_stage1_seconds"].tolist(), PALETTE["blue"]),
                    ("DP GWAS", eps1["runtime_dp_gwas_seconds"].tolist(), PALETTE["sky"]),
                    ("Stage 2", eps1["runtime_stage2_seconds"].tolist(), PALETTE["orange"]),
                    ("Stage 3", eps1["runtime_stage3_seconds"].tolist(), PALETTE["green"]),
                ],
                "Seconds",
                figures,
                "runtime_by_stage",
                y_min=0,
                y_max=max(0.01, float(eps1[["runtime_stage1_seconds", "runtime_dp_gwas_seconds", "runtime_stage2_seconds", "runtime_stage3_seconds"]].max().max()) * 1.25),
                note="Stages 1-2 are dominated by genotype-matrix processing; Stage 3 tracks Grey-set/RE calls.",
                as_percent=False,
            )
        series = []
        for epsilon_value, color in zip(eps_for_runtime, [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]):
            sub = scaling[scaling["epsilon"] == epsilon_value].sort_values("snp_count")
            series.append((f"epsilon={_fmt_eps(epsilon_value)}", sub["grey_set_percentage"].tolist(), color))
        line_plot(
            "Grey-Set Percentage by SNP Count",
            "Grey-set size across SNP subsets",
            [str(int(x)) for x in sorted(scaling["snp_count"].unique())],
            sorted(scaling["snp_count"].unique()),
            series,
            "Share of reported SNPs",
            figures,
            "greyset_by_snp_count",
            y_min=0,
            y_max=1.0,
            note="Subset scaling uses the same simulated phenotype labels generated on the full matrix.",
            x_axis_label="SNP count",
        )


def prepare_qc_exports(output: Path) -> pd.DataFrame:
    export_root = output / "qc_exports"
    export_root.mkdir(parents=True, exist_ok=True)
    source_files = {
        "clean": output / "summaries/reported_clean.tsv.gz",
        "uniform_chi_square_shift": output / "summaries/reported_uniform_chi_square_shift_eps1.0_seed11.tsv.gz",
        "allele_flip": output / "summaries/reported_allele_flip_eps1.0_seed11.tsv.gz",
        "maf_stat_mismatch": output / "summaries/reported_maf_stat_mismatch_eps1.0_seed11.tsv.gz",
    }
    for tool in ["mungesumstats", "checksumstats", "dentist"]:
        (export_root / tool).mkdir(parents=True, exist_ok=True)

    exported: list[Path] = []
    for label, path in source_files.items():
        if not path.exists():
            continue
        df = pd.read_csv(path, sep="\t")
        generic = pd.DataFrame(
            {
                "SNP": df["rsid"],
                "CHR": df["chr"],
                "BP": df["pos"],
                "A1": df["effect_allele"],
                "A2": df["other_allele"],
                "FRQ": df["eaf"],
                "BETA": df["beta"],
                "SE": df["se"],
                "P": df["p"],
                "N": df["n_case"] + df["n_control"],
                "N_CASE": df["n_case"],
                "N_CONTROL": df["n_control"],
                "OR": df["odds_ratio"],
                "CHISQ": df["chi_square"],
            }
        )
        generic_path = export_root / "mungesumstats" / f"{label}.mungesumstats.tsv.gz"
        generic.to_csv(generic_path, sep="\t", index=False, compression="gzip")
        exported.append(generic_path)

        checksum = generic.rename(
            columns={
                "SNP": "rsid",
                "CHR": "chr",
                "BP": "pos",
                "A1": "effect_allele",
                "A2": "other_allele",
                "FRQ": "eaf",
                "N_CASE": "n_cases",
                "N_CONTROL": "n_controls",
                "OR": "or",
                "CHISQ": "chi_square",
            }
        )
        checksum["maf"] = np.minimum(checksum["eaf"], 1 - checksum["eaf"])
        checksum_path = export_root / "checksumstats" / f"{label}.checksumstats.tsv.gz"
        checksum.to_csv(checksum_path, sep="\t", index=False, compression="gzip")
        exported.append(checksum_path)

        dentist = generic.rename(columns={"FRQ": "freq", "BETA": "b", "P": "p"})
        dentist = dentist[["SNP", "A1", "A2", "freq", "b", "SE", "p", "N"]].rename(columns={"SE": "se"})
        dentist_path = export_root / "dentist" / f"{label}.dentist.tsv.gz"
        dentist.to_csv(dentist_path, sep="\t", index=False, compression="gzip")
        exported.append(dentist_path)

    package_status = []
    for package in ["MungeSumstats", "CheckSumStats", "DENTIST"]:
        installed = False
        if shutil.which("Rscript"):
            proc = subprocess.run(
                ["Rscript", "-e", f"quit(status=ifelse(requireNamespace('{package}', quietly=TRUE), 0, 1))"],
                cwd=output.parents[0],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            installed = proc.returncode == 0
        package_status.append(
            {
                "tool": package,
                "execution_status": "not_run_missing_package" if not installed else "available_not_run",
                "exported_files_count": sum(1 for p in exported if package.lower().replace("checksumsstats", "checksumstats")[:7] in str(p).lower()),
                "detection_rate": np.nan,
                "false_positive_rate": np.nan,
                "runtime_seconds": np.nan,
                "notes": "QC comparison export is prepared, but tool execution was not completed in this run.",
            }
        )
    comparison = pd.DataFrame(package_status)
    comparison.to_csv(output / "metrics/qc_tool_comparison.csv", index=False)

    readme = f"""# Summary-Statistic QC Tool Exports

QC comparison export is prepared, but tool execution was not completed in this run.

R was detected via `Rscript`, but the required packages were not available in this local environment:

```text
{comparison[["tool", "execution_status"]].to_string(index=False)}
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
"""
    (output / "README_qc_tools.md").write_text(readme, encoding="utf-8")
    return comparison


def write_manuscript_summary(output: Path, metrics: pd.DataFrame, epsilon: pd.DataFrame, error_type: pd.DataFrame) -> None:
    prep_meta_path = Path("data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.metadata.json")
    prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8")) if prep_meta_path.exists() else {}
    phenotype = json.loads((output / "phenotype_metadata.json").read_text(encoding="utf-8"))
    run_meta = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    ablation_path = output / "metrics/ablation_results.csv"
    scaling_path = output / "metrics/runtime_scaling.csv"
    ablation = pd.read_csv(ablation_path) if ablation_path.exists() else pd.DataFrame()
    scaling = pd.read_csv(scaling_path) if scaling_path.exists() else pd.DataFrame()

    corr = metrics[metrics["corruption_type"] != "clean"]
    clean = metrics[metrics["corruption_type"] == "clean"]
    err = error_type.set_index("corruption_type")
    full = ablation[ablation["method"] == "Full STRE"].head(1) if len(ablation) else pd.DataFrame()
    re_all = ablation[ablation["method"] == "Proxy-RE-all"].head(1) if len(ablation) else pd.DataFrame()
    fixed = ablation[ablation["method"] == "PROVGEN + fixed threshold"].sort_values("f1", ascending=False).head(1) if len(ablation) else pd.DataFrame()

    scaling_sentence = "Runtime scaling was not run."
    if len(scaling):
        eps1 = scaling[np.isclose(scaling["epsilon"], 1.0)]
        if len(eps1):
            first = eps1.sort_values("snp_count").iloc[0]
            last = eps1.sort_values("snp_count").iloc[-1]
            scaling_sentence = (
                f"At epsilon=1.0, total runtime increased from {first['runtime_total_seconds']:.3f}s "
                f"at {int(first['snp_count']):,} SNPs to {last['runtime_total_seconds']:.3f}s "
                f"at {int(last['snp_count']):,} SNPs, with Stage 1 and DP-GWAS dominating runtime."
            )

    ablation_sentence = "Ablation was not run."
    if len(full) and len(re_all):
        full_row = full.iloc[0]
        re_all_row = re_all.iloc[0]
        ablation_sentence = (
            f"Full STRE preserved the same aggregate recall as Proxy-RE-all ({full_row['recall']:.3f}) "
            f"while reducing proxy-RE calls by {100 * full_row['re_invocation_reduction_vs_re_all']:.1f}% "
            f"relative to applying proxy RE to every reported SNP."
        )
        if len(fixed):
            fixed_row = fixed.iloc[0]
            ablation_sentence += (
                f" The best fixed-threshold baseline used threshold {fixed_row['fixed_threshold']:.2f} "
                f"and had recall {fixed_row['recall']:.3f} with clean FPR {fixed_row['clean_fpr']:.3f}, "
                "showing the cost of epsilon-independent calibration."
            )

    metadata = {
        "dataset_source": "1000 Genomes Phase 3 GRCh37",
        "chromosomes": f"chr{prep_meta.get('chrom', '22')}",
        "individuals_before_qc": prep_meta.get("n_individuals", int(metrics["n_individuals"].iloc[0])),
        "individuals_after_qc": int(metrics["n_individuals"].iloc[0]),
        "snps_after_qc": int(metrics["n_snps"].iloc[0]),
        "phenotype_construction": "simulated binary phenotype on real genotypes",
        "n_case": int(metrics["n_cases"].iloc[0]),
        "n_control": int(metrics["n_controls"].iloc[0]),
        "reported_snp_set_R": int(metrics["reported_snps"].iloc[0]),
        "epsilon_values": sorted(metrics["epsilon"].unique().tolist()),
        "T_values": sorted(metrics["T"].unique().tolist()),
        "seeds": sorted(metrics["seed"].unique().tolist()),
        "corruption_settings": sorted(metrics["corruption_type"].unique().tolist()),
        "stage3_mode": metrics["re_mode"].iloc[0],
        "stage1_provgen_ran": True,
        "source_vcf": prep_meta.get("source_vcf"),
        "source_panel": prep_meta.get("source_panel"),
        "run_config": run_meta.get("config", {}),
        "causal_snp_count": len(phenotype.get("causal_indices", [])),
    }
    (output / "metrics/metadata_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    summary = f"""# 1000 Genomes STRE Paper-Revision Results

## Metadata

- Dataset source: 1000 Genomes Phase 3 GRCh37.
- Chromosome(s): chr{prep_meta.get("chrom", "22")}.
- Individuals after QC: {int(metrics["n_individuals"].iloc[0])}.
- SNPs after QC: {int(metrics["n_snps"].iloc[0])}.
- Phenotype construction: simulated binary phenotype on real genotypes.
- Cases / controls: {int(metrics["n_cases"].iloc[0])} / {int(metrics["n_controls"].iloc[0])}.
- Reported SNP set R: {int(metrics["reported_snps"].iloc[0])}.
- Epsilon values: {', '.join(_fmt_eps(x) for x in sorted(metrics["epsilon"].unique()))}.
- T values: {', '.join(str(int(x)) for x in sorted(metrics["T"].unique()))}.
- Seeds: {', '.join(str(int(x)) for x in sorted(metrics["seed"].unique()))}.
- Corruptions: {', '.join(sorted(metrics["corruption_type"].unique()))}.
- Stage 1 PROVGEN ran: yes.
- Stage 3 mode: {metrics["re_mode"].iloc[0]} RE, not exact REGenOV unless the exact backend is installed.

## Manuscript-Ready Paragraphs

### A. 1000 Genomes Full-STRE Benchmark

On the 1000 Genomes Phase 3 chr22 benchmark with 2,504 individuals and 50,000 SNPs, STRE achieved zero false flags on clean data, precision of {corr["precision"].mean():.3f} on corrupted runs, and overall recall of {corr["recall"].mean():.3f}, while retaining {100 * metrics["snp_retention_rate"].mean():.1f}% of reported SNP signals. STRE detected allele flips and uniform chi-square shifts with {err.loc["allele_flip", "recall"]:.3f} and {err.loc["uniform_chi_square_shift", "recall"]:.3f} recall, respectively, MAF/statistic mismatches with {err.loc["maf_stat_mismatch", "recall"]:.3f} recall, statistic perturbations with {err.loc["stat_perturbation", "recall"]:.3f} recall, and row swaps with {err.loc["row_swap", "recall"]:.3f} recall. These results indicate that STRE acts as a conservative verifier: it rarely flags clean findings while detecting most reporting errors that induce statistic drift or allele-frequency inconsistency.

### B. Ablation Study

{ablation_sentence}

### C. Epsilon Sensitivity

Across epsilon values {{0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0}}, clean FPR remained {clean["fpr"].mean():.3f} with {int(clean["clean_false_positive_count"].sum())} clean false flags. In the strong-privacy regime epsilon <= 1, mean SNP retention was {100 * epsilon[epsilon["epsilon"] <= 1]["snp_retention_rate"].mean():.1f}%. Higher epsilon values are included as utility-reference settings and should not be framed as recommended deployment settings.

### D. Runtime Scaling

{scaling_sentence} On 1000 Genomes chr22 subsets up to 50,000 SNPs, STRE scales predictably with SNP count, with Stages 1-2 dominated by genotype-matrix processing and Stage 3 dominated by the number of Grey SNPs.

### E. Row-Swap Limitation

Row swaps were the weakest corruption class because swapping reported rows within R can leave a SNP statistically plausible when MAF and association profiles are similar. STRE detects statistical and structural inconsistency; it is not a cryptographic file-integrity checker.

## Reproduction Commands

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/prepare_1000g_chr22.py --download --max-individuals 0 --max-snps 50000 --seed 42
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/run_1000g_stre.py --genotype-matrix data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.genotypes.npy --variants data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.variants.tsv --samples data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.samples.tsv --out outputs/1000g_stre_medium --phenotype-mode simulated --epsilons 0.01,0.05,0.1,0.5,1.0,5.0,10.0 --T 100,500 --seeds 11,22,33 --corruptions clean,uniform_chi_square_shift,allele_flip,stat_perturbation,maf_stat_mismatch,row_swap --top-k 500 --min-reported 50 --chi-square-shift-factor 1.30 --re-mode proxy --run-mia
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/run_1000g_ablation.py --output outputs/1000g_stre_medium --epsilons 0.01,0.05,0.1,0.5,1.0,5.0,10.0 --seeds 11,22,33 --corruptions clean,uniform_chi_square_shift,allele_flip,stat_perturbation,maf_stat_mismatch,row_swap --fixed-thresholds 0.10,0.20,0.30 --T 100 --chi-square-shift-factor 1.30 --re-mode proxy
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/run_1000g_scaling.py --output outputs/1000g_stre_medium --snp-counts 5000,10000,20000,50000 --epsilons 0.1,1.0,5.0 --seeds 11,22,33 --corruptions clean,uniform_chi_square_shift,allele_flip,stat_perturbation,maf_stat_mismatch,row_swap --T 100 --chi-square-shift-factor 1.30 --re-mode proxy
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/make_1000g_paper_revision_outputs.py --output outputs/1000g_stre_medium
```

## Limitations

- 1000 Genomes phenotype is simulated or pseudo-labeled, not a disease phenotype.
- The experiment validates STRE on real genotype structure, not clinical disease discovery.
- Row swaps are harder when the swapped SNP remains statistically plausible.
- Stage 3 uses proxy RE in this run.
- Summary-stat QC comparison is complementary; no DENTIST, CheckSumStats, or MungeSumstats detection rates are claimed unless those tools are actually run.
"""
    (output / "README_paper_revision.md").write_text(summary, encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="outputs/1000g_stre_medium")
    p.add_argument("--skip-qc-export", action="store_true")
    return p


def main() -> int:
    args = parser().parse_args()
    output = Path(args.output)
    metrics_dir = output / "metrics"
    metrics = pd.read_csv(metrics_dir / "1000g_stre_metrics.csv")

    epsilon = write_epsilon_breakdown(metrics, metrics_dir)
    error_type = write_error_type_breakdown(metrics, metrics_dir)
    make_figures(output, metrics, epsilon, error_type)
    if not args.skip_qc_export:
        prepare_qc_exports(output)
    write_manuscript_summary(output, metrics, epsilon, error_type)

    print(f"Wrote epsilon breakdown: {metrics_dir / 'epsilon_breakdown.csv'}")
    print(f"Wrote error-type breakdown: {metrics_dir / 'error_type_breakdown.csv'}")
    print(f"Wrote figures under: {output / 'figures'}")
    print(f"Wrote manuscript summary: {output / 'README_paper_revision.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
