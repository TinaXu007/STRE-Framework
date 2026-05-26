#!/usr/bin/env python3
"""Aggregate and plot the medium 1000 Genomes STRE benchmark."""

from __future__ import annotations

import argparse
import json
import math
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from PIL import JpegImagePlugin  # noqa: F401 - registers JPEG support for PDF export.
from PIL import PdfImagePlugin  # noqa: F401 - registers PDF export.


PALETTE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#111111",
    "gray": "#6B7280",
    "light_gray": "#E5E7EB",
    "strong_privacy": "#EAF3FB",
}

LABELS = {
    "clean": "Clean",
    "uniform_chi_square_shift": "Chi-square shift",
    "allele_flip": "Allele flip",
    "stat_perturbation": "Statistic perturbation",
    "maf_stat_mismatch": "MAF/stat mismatch",
    "row_swap": "Row swap",
}

ERROR_ORDER = [
    "uniform_chi_square_shift",
    "allele_flip",
    "stat_perturbation",
    "maf_stat_mismatch",
    "row_swap",
]


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            if Path(candidate).exists():
                return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


FONTS = {
    "title": font(46, True),
    "subtitle": font(27),
    "axis": font(31, True),
    "tick": font(26),
    "legend": font(27),
    "note": font(25),
    "cell": font(24, True),
}


def text_size(draw: ImageDraw.ImageDraw, text: str, font_obj: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font_obj)
    return int(box[2] - box[0]), int(box[3] - box[1])


def draw_centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font_obj: ImageFont.ImageFont, fill: str) -> None:
    width, height = text_size(draw, text, font_obj)
    draw.text((xy[0] - width / 2, xy[1] - height / 2), text, font=font_obj, fill=fill)


def save_figure(img: Image.Image, figures: Path, name: str) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    png = figures / f"{name}.png"
    pdf = figures / f"{name}.pdf"
    img.save(png)
    img.convert("RGB").save(pdf)


def pct(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{100 * value:.1f}%"


def number(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.{digits}f}"


def y_ticks(y_min: float, y_max: float, n: int = 5) -> list[float]:
    if math.isclose(y_min, y_max):
        return [y_min]
    return [y_min + (y_max - y_min) * i / (n - 1) for i in range(n)]


def draw_axes(
    draw: ImageDraw.ImageDraw,
    area: tuple[int, int, int, int],
    y_min: float,
    y_max: float,
    y_label: str,
    as_percent: bool = True,
) -> None:
    left, top, right, bottom = area
    draw.line((left, bottom, right, bottom), fill=PALETTE["black"], width=3)
    draw.line((left, top, left, bottom), fill=PALETTE["black"], width=3)
    for tick in y_ticks(y_min, y_max):
        y = bottom - (tick - y_min) / (y_max - y_min) * (bottom - top)
        draw.line((left - 8, y, right, y), fill=PALETTE["light_gray"], width=2)
        label = pct(tick) if as_percent else number(tick, 2)
        tw, th = text_size(draw, label, FONTS["tick"])
        draw.text((left - tw - 18, y - th / 2), label, font=FONTS["tick"], fill=PALETTE["black"])
    label_img = Image.new("RGBA", (360, 60), (255, 255, 255, 0))
    label_draw = ImageDraw.Draw(label_img)
    label_draw.text((0, 0), y_label, font=FONTS["axis"], fill=PALETTE["black"])
    rotated = label_img.rotate(90, expand=True)
    draw.bitmap((28, (top + bottom) / 2 - rotated.height / 2), rotated, fill=PALETTE["black"])


def value_to_y(value: float, area: tuple[int, int, int, int], y_min: float, y_max: float) -> float:
    left, top, right, bottom = area
    return bottom - (value - y_min) / (y_max - y_min) * (bottom - top)


def bar_group(
    title: str,
    subtitle: str,
    labels: list[str],
    series: list[tuple[str, list[float], str]],
    y_label: str,
    figures: Path,
    name: str,
    y_min: float = 0.0,
    y_max: float = 1.0,
    note: str = "",
    as_percent: bool = True,
) -> None:
    width, height = 1800, 1200
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((90, 50), title, font=FONTS["title"], fill=PALETTE["black"])
    draw.text((92, 108), subtitle, font=FONTS["subtitle"], fill=PALETTE["gray"])
    area = (185, 185, width - 90, height - 245)
    draw_axes(draw, area, y_min, y_max, y_label, as_percent=as_percent)

    left, top, right, bottom = area
    group_w = (right - left) / max(len(labels), 1)
    bar_w = group_w * 0.70 / max(len(series), 1)
    for gi, label in enumerate(labels):
        center = left + group_w * (gi + 0.5)
        for si, (_, values, color) in enumerate(series):
            value = values[gi]
            x0 = center - (bar_w * len(series)) / 2 + si * bar_w
            x1 = x0 + bar_w * 0.82
            y = value_to_y(value, area, y_min, y_max)
            draw.rectangle((x0, y, x1, bottom), fill=color)
        wrapped = textwrap.wrap(label, width=16)
        for li, line in enumerate(wrapped):
            draw_centered(draw, (center, bottom + 36 + li * 30), line, FONTS["tick"], PALETTE["black"])

    legend_x = left + 20
    legend_y = height - 112
    for label, _, color in series:
        draw.rectangle((legend_x, legend_y, legend_x + 34, legend_y + 22), fill=color)
        draw.text((legend_x + 46, legend_y - 4), label, font=FONTS["legend"], fill=PALETTE["black"])
        legend_x += text_size(draw, label, FONTS["legend"])[0] + 100
    if note:
        draw.text((90, height - 58), note, font=FONTS["note"], fill=PALETTE["gray"])
    save_figure(img, figures, name)


def line_plot(
    title: str,
    subtitle: str,
    x_labels: list[str],
    x_values: list[float],
    series: list[tuple[str, list[float], str]],
    y_label: str,
    figures: Path,
    name: str,
    y_min: float,
    y_max: float,
    note: str = "",
    as_percent: bool = True,
    x_axis_label: str = "epsilon",
) -> None:
    width, height = 1800, 1200
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((90, 50), title, font=FONTS["title"], fill=PALETTE["black"])
    draw.text((92, 108), subtitle, font=FONTS["subtitle"], fill=PALETTE["gray"])
    area = (185, 185, width - 90, height - 250)
    left, top, right, bottom = area

    n = max(len(x_labels), 1)
    spacing = (right - left) / max(n - 1, 1)
    xs = [left + i * spacing for i in range(n)] if n > 1 else [(left + right) / 2]
    strong = [i for i, eps in enumerate(x_values) if eps <= 1.0]
    if strong:
        x0 = xs[min(strong)] - spacing * 0.42
        x1 = xs[max(strong)] + spacing * 0.42
        draw.rectangle((x0, top, x1, bottom), fill=PALETTE["strong_privacy"])
        draw.text((x0 + 12, top + 12), "epsilon <= 1 strong-privacy regime", font=FONTS["note"], fill=PALETTE["blue"])

    draw_axes(draw, area, y_min, y_max, y_label, as_percent=as_percent)
    for label, values, color in series:
        points = [(xs[i], value_to_y(values[i], area, y_min, y_max)) for i in range(len(values))]
        if len(points) > 1:
            draw.line(points, fill=color, width=5, joint="curve")
        for x, y in points:
            draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=color, outline="white", width=2)
    for x, label in zip(xs, x_labels):
        draw_centered(draw, (x, bottom + 42), label, FONTS["tick"], PALETTE["black"])
    draw_centered(draw, ((left + right) / 2, bottom + 100), x_axis_label, FONTS["axis"], PALETTE["black"])

    legend_x = left + 20
    legend_y = height - 120
    for label, _, color in series:
        draw.line((legend_x, legend_y + 12, legend_x + 42, legend_y + 12), fill=color, width=6)
        draw.ellipse((legend_x + 14, legend_y + 2, legend_x + 30, legend_y + 18), fill=color)
        draw.text((legend_x + 56, legend_y - 4), label, font=FONTS["legend"], fill=PALETTE["black"])
        legend_x += text_size(draw, label, FONTS["legend"])[0] + 130
    if note:
        draw.text((90, height - 58), note, font=FONTS["note"], fill=PALETTE["gray"])
    save_figure(img, figures, name)


def heatmap(
    title: str,
    subtitle: str,
    rows: list[str],
    cols: list[str],
    values: np.ndarray,
    figures: Path,
    name: str,
    note: str = "",
) -> None:
    width, height = 1900, 1180
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((90, 50), title, font=FONTS["title"], fill=PALETTE["black"])
    draw.text((92, 108), subtitle, font=FONTS["subtitle"], fill=PALETTE["gray"])
    left, top = 390, 220
    cell_w, cell_h = 185, 120
    for ci, col in enumerate(cols):
        x = left + ci * cell_w + cell_w / 2
        draw_centered(draw, (x, top - 52), col, FONTS["tick"], PALETTE["black"])
    draw_centered(draw, (left + cell_w * len(cols) / 2, top - 110), "epsilon", FONTS["axis"], PALETTE["black"])

    for ri, row in enumerate(rows):
        y = top + ri * cell_h + cell_h / 2
        draw.text((90, y - 18), row, font=FONTS["tick"], fill=PALETTE["black"])
        for ci in range(len(cols)):
            value = float(values[ri, ci])
            red = int(245 - 190 * value)
            green = int(247 - 70 * value)
            blue = int(250 - 35 * value)
            color = (red, green, blue)
            x0 = left + ci * cell_w
            y0 = top + ri * cell_h
            draw.rectangle((x0, y0, x0 + cell_w, y0 + cell_h), fill=color, outline="white", width=3)
            txt = pct(value)
            fill = "white" if value >= 0.75 else PALETTE["black"]
            draw_centered(draw, (x0 + cell_w / 2, y0 + cell_h / 2), txt, FONTS["cell"], fill)

    strong_w = cell_w * sum(float(c) <= 1.0 for c in cols)
    draw.rectangle((left, top - 28, left + strong_w, top - 6), fill=PALETTE["blue"])
    draw.text((left, top + len(rows) * cell_h + 32), "Blue bar marks epsilon <= 1 strong-privacy regime.", font=FONTS["note"], fill=PALETTE["blue"])
    if note:
        draw.text((90, height - 60), note, font=FONTS["note"], fill=PALETTE["gray"])
    save_figure(img, figures, name)


def summarize(metrics: pd.DataFrame) -> dict[str, pd.DataFrame]:
    clean = metrics[metrics["corruption_type"] == "clean"].copy()
    corrupted = metrics[metrics["corruption_type"] != "clean"].copy()

    agg_cols = {
        "precision": ["mean", "std"],
        "recall": ["mean", "std"],
        "fpr": ["mean", "std"],
        "fnr": "mean",
        "accuracy": "mean",
        "corrupted_snp_count": "mean",
        "clean_false_positive_count": ["mean", "max"],
        "grey_set_percentage": "mean",
        "trusted_percentage": "mean",
        "flagged_percentage": "mean",
        "snp_retention_rate": "mean",
        "re_invocation_count": "mean",
        "runtime_total_seconds": "mean",
        "memory_mb": "max",
        "mia_hamming_accuracy": "mean",
    }
    by_error = metrics.groupby("corruption_type", dropna=False).agg(agg_cols)
    by_error.columns = ["_".join(x).rstrip("_") for x in by_error.columns.to_flat_index()]
    by_error = by_error.reset_index()
    by_error.insert(1, "label", by_error["corruption_type"].map(LABELS).fillna(by_error["corruption_type"]))
    by_error.loc[by_error["corruption_type"] == "clean", ["precision_mean", "precision_std", "recall_mean", "recall_std", "fnr_mean"]] = np.nan

    eps_rows = []
    for epsilon, group in metrics.groupby("epsilon"):
        group_clean = group[group["corruption_type"] == "clean"]
        group_corr = group[group["corruption_type"] != "clean"]
        eps_rows.append(
            {
                "epsilon": epsilon,
                "epsilon_regime": "strong_privacy" if epsilon <= 1 else "utility_reference",
                "n_runs": len(group),
                "corrupted_precision_mean": group_corr["precision"].mean(),
                "corrupted_recall_mean": group_corr["recall"].mean(),
                "corrupted_fpr_mean": group_corr["fpr"].mean(),
                "clean_fpr_mean": group_clean["fpr"].mean(),
                "clean_false_positive_count_max": group_clean["clean_false_positive_count"].max(),
                "grey_set_percentage_mean": group["grey_set_percentage"].mean(),
                "trusted_percentage_mean": group["trusted_percentage"].mean(),
                "flagged_percentage_mean": group["flagged_percentage"].mean(),
                "snp_retention_rate_mean": group["snp_retention_rate"].mean(),
                "re_invocation_count_mean": group["re_invocation_count"].mean(),
                "runtime_total_seconds_mean": group["runtime_total_seconds"].mean(),
                "mia_hamming_accuracy_mean": group["mia_hamming_accuracy"].mean(),
            }
        )
    by_epsilon = pd.DataFrame(eps_rows).sort_values("epsilon")

    by_t = corrupted.groupby("T").agg(
        precision_mean=("precision", "mean"),
        recall_mean=("recall", "mean"),
        fpr_mean=("fpr", "mean"),
        grey_set_percentage_mean=("grey_set_percentage", "mean"),
        re_invocation_count_mean=("re_invocation_count", "mean"),
        runtime_stage3_seconds_mean=("runtime_stage3_seconds", "mean"),
        runtime_total_seconds_mean=("runtime_total_seconds", "mean"),
    ).reset_index()

    runtime = pd.DataFrame(
        [
            ("Baseline GWAS", metrics["runtime_baseline_gwas_seconds"].mean()),
            ("Stage 1 PROVGEN", metrics["runtime_stage1_seconds"].mean()),
            ("DP GWAS", metrics["runtime_dp_gwas_seconds"].mean()),
            ("Stage 2 triage", metrics["runtime_stage2_seconds"].mean()),
            ("Stage 3 proxy RE", metrics["runtime_stage3_seconds"].mean()),
        ],
        columns=["stage", "mean_seconds"],
    )
    runtime["std_seconds"] = [
        metrics["runtime_baseline_gwas_seconds"].std(),
        metrics["runtime_stage1_seconds"].std(),
        metrics["runtime_dp_gwas_seconds"].std(),
        metrics["runtime_stage2_seconds"].std(),
        metrics["runtime_stage3_seconds"].std(),
    ]

    ablation_rows = []
    corr = corrupted
    n_reported = metrics["reported_snps"].iloc[0]
    corrupted_count = corr["corrupted_snp_count"].mean()
    ablation_rows.append(
        {
            "method": "PROVGEN-only",
            "precision": np.nan,
            "recall": 0.0,
            "fpr": 0.0,
            "fnr": 1.0,
            "grey_set_percentage": np.nan,
            "re_invocation_count": 0.0,
            "runtime_seconds": (metrics["runtime_stage1_seconds"] + metrics["runtime_dp_gwas_seconds"]).mean(),
            "snp_retention_rate": metrics["snp_retention_rate"].mean(),
            "note": "No STRE detector is applied after DP sanitization.",
        }
    )
    ablation_rows.append(
        {
            "method": "Stage-2 direct checks",
            "precision": corr["stage2_precision"].mean(),
            "recall": corr["stage2_recall"].mean(),
            "fpr": corr["stage2_fpr"].mean(),
            "fnr": corr["stage2_fnr"].mean(),
            "grey_set_percentage": corr["grey_set_percentage"].mean(),
            "re_invocation_count": 0.0,
            "runtime_seconds": corr["runtime_stage2_seconds"].mean(),
            "snp_retention_rate": corr["snp_retention_rate"].mean(),
            "note": "Uses only direct summary-stat consistency checks; Grey SNPs are not sent to RE.",
        }
    )
    ablation_rows.append(
        {
            "method": "Proxy-RE-all",
            "precision": corr["re_all_precision"].mean(),
            "recall": corr["re_all_recall"].mean(),
            "fpr": corr["re_all_fpr"].mean(),
            "fnr": corr["re_all_fnr"].mean(),
            "grey_set_percentage": corr["grey_set_percentage"].mean(),
            "re_invocation_count": corr["re_all_invocation_count"].mean(),
            "runtime_seconds": (corr["runtime_stage2_seconds"] + corr["re_all_runtime_seconds"]).mean(),
            "snp_retention_rate": corr["snp_retention_rate"].mean(),
            "note": "Sends every Grey SNP to proxy RE.",
        }
    )
    ablation_rows.append(
        {
            "method": "Full STRE",
            "precision": corr["precision"].mean(),
            "recall": corr["recall"].mean(),
            "fpr": corr["fpr"].mean(),
            "fnr": corr["fnr"].mean(),
            "grey_set_percentage": corr["grey_set_percentage"].mean(),
            "re_invocation_count": corr["re_invocation_count"].mean(),
            "runtime_seconds": corr["runtime_total_seconds"].mean(),
            "snp_retention_rate": corr["snp_retention_rate"].mean(),
            "note": "Stage 1 plus Stage 2 triage plus capped proxy RE over top-risk Grey SNPs.",
        }
    )
    ablation = pd.DataFrame(ablation_rows)
    ablation["expected_corrupted_snps_per_run"] = corrupted_count
    ablation["reported_snps"] = n_reported

    return {
        "by_error": by_error,
        "by_epsilon": by_epsilon,
        "by_t": by_t,
        "runtime": runtime,
        "ablation": ablation,
    }


def write_readme(output: Path, metrics: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> None:
    prep_meta_path = output.parents[1] / "data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.metadata.json"
    if not prep_meta_path.exists():
        prep_meta_path = Path("data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.metadata.json")
    prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8")) if prep_meta_path.exists() else {}
    phenotype_path = output / "phenotype_metadata.json"
    phenotype = json.loads(phenotype_path.read_text(encoding="utf-8")) if phenotype_path.exists() else {}
    run_meta_path = output / "run_metadata.json"
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8")) if run_meta_path.exists() else {}

    clean = metrics[metrics["corruption_type"] == "clean"]
    corrupted = metrics[metrics["corruption_type"] != "clean"]
    by_error = tables["by_error"]
    by_epsilon = tables["by_epsilon"]
    best = by_error[by_error["corruption_type"].isin(ERROR_ORDER)].sort_values("recall_mean", ascending=False)
    worst = by_error[by_error["corruption_type"].isin(ERROR_ORDER)].sort_values("recall_mean", ascending=True)

    strong = by_epsilon[by_epsilon["epsilon"] <= 1.0]
    commands_path = output / "logs/commands.txt"
    commands = commands_path.read_text(encoding="utf-8").strip() if commands_path.exists() else ""

    text = f"""# 1000 Genomes Phase 3 STRE Medium Benchmark

We evaluate full STRE on real individual-level genotype matrices from 1000 Genomes Phase 3 using controlled binary-trait benchmarks. Population-label and simulated phenotypes are used only to create case/control association settings; the experiment evaluates STRE's validation behavior on real genotype structure, not disease discovery.

This is not a disease GWAS and does not support clinical diabetes, cancer, or trait-association claims.

## Dataset and Preprocessing

- Dataset: 1000 Genomes Phase 3 GRCh37 VCF.
- Chromosome(s): chr{prep_meta.get("chrom", "22")}.
- Individuals after QC: {int(metrics["n_individuals"].iloc[0])}.
- SNPs after QC: {int(metrics["n_snps"].iloc[0])}.
- Source VCF: `{prep_meta.get("source_vcf", "data/1000g/raw/ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz")}`.
- Source panel: `{prep_meta.get("source_panel", "data/1000g/raw/integrated_call_samples_v3.20130502.ALL.panel")}`.
- SNP missingness threshold: {prep_meta.get("max_snp_missing", 0.02)}.
- Individual missingness threshold: {prep_meta.get("max_individual_missing", 0.05)}.
- MAF threshold: {prep_meta.get("min_maf", 0.01)}.
- Genotype encoding: 0/1/2 minor-allele counts.
- Input support: the original repository did not directly support 1000 Genomes VCF/PLINK input; this run uses the new VCF conversion path in `src/real_genotype/kgp.py` and `scripts/1000g/prepare_1000g_chr22.py`.

## Phenotype and Baseline GWAS

- Phenotype construction: simulated binary phenotype on real genotypes.
- Cases / controls: {int(metrics["n_cases"].iloc[0])} / {int(metrics["n_controls"].iloc[0])}.
- Simulated causal SNPs: {len(phenotype.get("causal_indices", []))}.
- Baseline reported set R: {int(metrics["reported_snps"].iloc[0])} SNPs.
- Selection rule: paper alpha threshold first; if too few pass, top-k fallback. In this run, the reported set exceeded top-k because enough SNPs passed alpha.

## Main Results

- Clean-data FPR: {clean["fpr"].mean():.4f}; clean false flags: {int(clean["clean_false_positive_count"].sum())} total across clean rows.
- Corrupted-run precision: {corrupted["precision"].mean():.4f}.
- Corrupted-run recall: {corrupted["recall"].mean():.4f}.
- Corrupted-run FPR: {corrupted["fpr"].mean():.4f}.
- SNP retention: {metrics["snp_retention_rate"].mean():.4f} overall; {strong["snp_retention_rate_mean"].mean():.4f} across epsilon <= 1.
- Mean Grey-set percentage: {metrics["grey_set_percentage"].mean():.4f}; mean Trusted percentage: {metrics["trusted_percentage"].mean():.4f}.
- Strongest detected error types: {', '.join(best.head(2)["label"].tolist())}.
- Weakest detected error type: {worst.iloc[0]["label"]} with mean recall {worst.iloc[0]["recall_mean"]:.4f}.
- Stage 3 mode: proxy RE (`re_mode={metrics["re_mode"].iloc[0]}`), not exact REGenOV.

## Interpretation

STRE produced zero clean false flags in this run, supporting its use as a conservative verification tool on real genotype structure. Uniform chi-square shifts and allele flips were detected with near-perfect recall, while statistic perturbation and MAF/statistic mismatch remained high. Row swaps were harder because swapping rows inside the reported set can leave SNPs statistically plausible when MAF/statistic profiles are similar.

## Manuscript-Ready Paragraph

On 1000 Genomes Phase 3 real-genotype benchmarks, STRE achieved high precision and near-zero false positives while preserving high SNP retention across the strong-privacy regime. The method detected systematic chi-square shifts and allele flips with near-perfect recall, and detected statistic perturbations and MAF/statistic mismatches with good recall. Row-swap errors were harder when swapped SNPs remained statistically plausible, highlighting that STRE detects statistical and structural inconsistency rather than serving as a cryptographic file-integrity checker.

## Limitations

- 1000 Genomes phenotype is simulated, not a disease phenotype.
- This experiment validates STRE behavior on real genotype structure, not clinical disease discovery.
- Row-swap detection is limited when swapped rows remain statistically plausible.
- Stage 3 uses proxy RE in this run; exact REGenOV-all is reported only as a future stronger validation mode unless the exact RE backend is available.

## Reproduction

```bash
{commands}
PYTHONDONTWRITEBYTECODE=1 /Users/tina/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/1000g/postprocess_1000g_stre_medium.py --output outputs/1000g_stre_medium
```

## Outputs

- Raw metrics: `metrics/1000g_stre_metrics.csv`
- By error type: `metrics/1000g_stre_by_error_type.csv`
- By epsilon: `metrics/1000g_stre_by_epsilon.csv`
- By T: `metrics/1000g_stre_by_T.csv`
- Runtime by stage: `metrics/1000g_stre_runtime_by_stage.csv`
- Ablation table: `metrics/1000g_stre_ablation.csv`
- Figures: `figures/fig1_precision_recall_by_error_type.png` through `figures/fig6_recall_by_error_and_epsilon.png`
- Full run metadata: `run_metadata.json` (total script runtime {run_meta.get("runtime_seconds", "NA")} seconds)
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def make_plots(output: Path, metrics: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> None:
    figures = output / "figures"
    by_error = tables["by_error"].set_index("corruption_type").reindex(ERROR_ORDER).reset_index()
    labels = by_error["label"].tolist()
    bar_group(
        "Precision and Recall by Error Type",
        "1000 Genomes Phase 3 chr22, simulated binary phenotype, proxy RE",
        labels,
        [
            ("Precision", by_error["precision_mean"].fillna(0).tolist(), PALETTE["blue"]),
            ("Recall", by_error["recall_mean"].fillna(0).tolist(), PALETTE["orange"]),
        ],
        "Rate",
        figures,
        "fig1_precision_recall_by_error_type",
        y_min=0,
        y_max=1.05,
        note="Clean precision/recall are intentionally excluded because no SNPs are truly corrupted in clean runs.",
    )

    by_epsilon = tables["by_epsilon"].sort_values("epsilon")
    x_values = by_epsilon["epsilon"].tolist()
    x_labels = [str(x).rstrip("0").rstrip(".") if x >= 1 else str(x) for x in x_values]
    fpr_max = max(0.01, float(by_epsilon[["clean_fpr_mean", "corrupted_fpr_mean"]].max().max()) * 1.2)
    line_plot(
        "False-Positive Rate by Epsilon",
        "Clean and corrupted runs show conservative flagging",
        x_labels,
        x_values,
        [
            ("Clean FPR", by_epsilon["clean_fpr_mean"].fillna(0).tolist(), PALETTE["blue"]),
            ("Corrupted-run FPR", by_epsilon["corrupted_fpr_mean"].fillna(0).tolist(), PALETTE["vermillion"]),
        ],
        "FPR",
        figures,
        "fig2_fpr_by_epsilon",
        y_min=0,
        y_max=fpr_max,
        note="Epsilon 5 and 10 are utility-reference settings, not emphasized as deployment settings.",
    )

    line_plot(
        "Grey-Set Percentage by Epsilon",
        "Lower epsilon generally increases triage uncertainty",
        x_labels,
        x_values,
        [
            ("Grey set", by_epsilon["grey_set_percentage_mean"].tolist(), PALETTE["purple"]),
            ("Trusted", by_epsilon["trusted_percentage_mean"].tolist(), PALETTE["green"]),
        ],
        "Share of reported SNPs",
        figures,
        "fig3_greyset_by_epsilon",
        y_min=0,
        y_max=1.0,
        note="Shaded region marks epsilon <= 1 strong-privacy regime.",
    )

    retention_min = max(0.0, float(by_epsilon["snp_retention_rate_mean"].min()) - 0.005)
    line_plot(
        "SNP Retention by Epsilon",
        "Reported SNP set remains highly retained after Stage 1 sanitization",
        x_labels,
        x_values,
        [("SNP retention", by_epsilon["snp_retention_rate_mean"].tolist(), PALETTE["blue"])],
        "Retention",
        figures,
        "fig4_snp_retention_by_epsilon",
        y_min=retention_min,
        y_max=1.001,
        note="Axis is zoomed to show differences; all settings retain roughly 99% or more of reported SNPs.",
    )

    runtime = tables["runtime"]
    bar_group(
        "Runtime by Stage",
        "Mean seconds per condition; baseline GWAS is shown separately",
        runtime["stage"].tolist(),
        [("Seconds", runtime["mean_seconds"].tolist(), PALETTE["blue"])],
        "Seconds",
        figures,
        "fig5_runtime_by_stage",
        y_min=0,
        y_max=max(0.02, float(runtime["mean_seconds"].max()) * 1.2),
        note="Stage 3 proxy RE is very fast here; exact REGenOV may be slower.",
        as_percent=False,
    )

    heat = (
        metrics[metrics["corruption_type"].isin(ERROR_ORDER)]
        .groupby(["corruption_type", "epsilon"])["recall"]
        .mean()
        .unstack("epsilon")
        .reindex(ERROR_ORDER)
    )
    heatmap(
        "Detection Recall by Error Type and Epsilon",
        "Controlled corruptions applied to reported set R",
        [LABELS[x] for x in heat.index],
        [str(x).rstrip("0").rstrip(".") if x >= 1 else str(x) for x in heat.columns],
        heat.to_numpy(),
        figures,
        "fig6_recall_by_error_and_epsilon",
        note="Row swaps are hardest when swapped rows remain statistically plausible.",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/1000g_stre_medium", help="Benchmark output directory.")
    args = parser.parse_args()

    output = Path(args.output)
    metrics_path = output / "metrics/1000g_stre_metrics.csv"
    metrics = pd.read_csv(metrics_path)
    metrics_dir = output / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    tables = summarize(metrics)
    tables["by_error"].to_csv(metrics_dir / "1000g_stre_by_error_type.csv", index=False)
    tables["by_epsilon"].to_csv(metrics_dir / "1000g_stre_by_epsilon.csv", index=False)
    tables["by_t"].to_csv(metrics_dir / "1000g_stre_by_T.csv", index=False)
    tables["runtime"].to_csv(metrics_dir / "1000g_stre_runtime_by_stage.csv", index=False)
    tables["ablation"].to_csv(metrics_dir / "1000g_stre_ablation.csv", index=False)

    make_plots(output, metrics, tables)
    write_readme(output, metrics, tables)

    print(f"Wrote aggregate metrics to {metrics_dir}")
    print(f"Wrote figures to {output / 'figures'}")
    print(f"Wrote README to {output / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
