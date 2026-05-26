"""Publication-ready plots for real GWAS experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _style():
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "font.family": "serif",
        }
    )


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_real_gwas_metrics(metrics_csv: str | Path, output_dir: str | Path) -> list[Path]:
    """Generate runtime, detection, and RE load plots from metrics CSV."""
    _style()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metrics_csv)
    if df.empty:
        return []

    saved: list[Path] = []
    plot_df = df.copy()
    plot_df["subset_label"] = plot_df["subset_size"].astype(str)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for (strategy, corruption), grp in plot_df.groupby(["strategy", "corruption_type"]):
        grp = grp.sort_values("n_snps")
        ax.plot(grp["n_snps"], grp["runtime_seconds"], marker="o", label=f"{strategy}: {corruption}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("SNPs")
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title("Real GWAS scalability")
    ax.legend(frameon=False, ncol=1)
    path = output / "fig_real_gwas_runtime"
    _save(fig, path)
    saved.append(path.with_suffix(".png"))

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    non_clean = plot_df[plot_df["corruption_type"] != "none"]
    for (strategy, corruption), grp in non_clean.groupby(["strategy", "corruption_type"]):
        grp = grp.sort_values("n_snps")
        ax.plot(grp["n_snps"], grp["detection_rate"], marker="o", label=f"{strategy}: {corruption}")
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("SNPs")
    ax.set_ylabel("Detection rate")
    ax.set_title("Corruption detection on real summary statistics")
    ax.legend(frameon=False, ncol=1)
    path = output / "fig_real_gwas_detection"
    _save(fig, path)
    saved.append(path.with_suffix(".png"))

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    selective = plot_df[plot_df["strategy"] == "selective_re"].copy()
    if not selective.empty:
        for corruption, grp in selective.groupby("corruption_type"):
            grp = grp.sort_values("grey_rate")
            ax.plot(grp["grey_rate"] * 100, grp["regenov_snps"], marker="o", label=corruption)
        ax.set_xlabel("Grey-set rate (%)")
        ax.set_ylabel("SNPs sent to RE")
        ax.set_title("Selective reverse-engineering load")
        ax.legend(frameon=False)
    path = output / "fig_real_gwas_greyset_load"
    _save(fig, path)
    saved.append(path.with_suffix(".png"))

    return saved
