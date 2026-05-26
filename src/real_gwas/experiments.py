"""Experiment orchestration for real GWAS summary-statistics revisions."""

from __future__ import annotations

import json
import math
import resource
import hashlib
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .corruption import apply_corruption
from .harmonization import estimate_hwe_counts, harmonize_sumstats
from .ingestion import read_reference_af, read_sumstats
from .qc_exports import export_qc_formats

DEFAULT_SUBSET_SIZES = (1_000, 10_000, 50_000, 100_000, None)
DEFAULT_GREY_RATES = (0.01, 0.05, 0.10, 0.25, 0.50)
DEFAULT_CORRUPTIONS = (
    "none",
    "uniform_chi_square_inflation",
    "random_snp_row_swap",
    "maf_statistic_mismatch",
    "allele_strand_flip",
    "p_value_truncation",
)


@dataclass
class RealGWASConfig:
    sumstats_path: str | Path
    reference_af_path: Optional[str | Path] = None
    provider: str = "auto"
    reference_provider: str = "auto"
    output_dir: str | Path = "outputs/real_gwas"
    subset_sizes: Iterable[Optional[int]] = field(default_factory=lambda: DEFAULT_SUBSET_SIZES)
    grey_rates: Iterable[float] = field(default_factory=lambda: DEFAULT_GREY_RATES)
    corruptions: Iterable[str] = field(default_factory=lambda: DEFAULT_CORRUPTIONS)
    chunksize: int = 1_000_000
    max_rows: Optional[int] = None
    corruption_fraction: float = 0.05
    seed: int = 42
    regenov_mode: str = "proxy"  # proxy, exact, off
    exact_limit: Optional[int] = None
    default_cases: int = 5_000
    default_controls: int = 5_000
    freq_tolerance: float = 0.15
    maf_threshold: float = 0.05
    chi_relative_tolerance: float = 0.10
    export_qc: bool = False
    make_plots: bool = True


def _memory_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def _as_bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[column].map(lambda value: False if pd.isna(value) else bool(value))


def triage_summary_stats(
    df: pd.DataFrame,
    freq_tolerance: float = 0.15,
    chi_relative_tolerance: float = 0.10,
) -> pd.DataFrame:
    """Fast STRE-style summary-stat triage before reverse engineering."""
    out = df.copy()
    out["p_invalid"] = False
    if "p" in out.columns:
        p = pd.to_numeric(out["p"], errors="coerce")
        out["p_invalid"] = p.isna() | (p <= 0) | (p > 1)

    out["chi_relative_delta"] = 0.0
    if {"chi_square_from_beta_se", "chi_square_from_p"}.issubset(out.columns):
        a = pd.to_numeric(out["chi_square_from_beta_se"], errors="coerce")
        b = pd.to_numeric(out["chi_square_from_p"], errors="coerce")
        denom = np.maximum(np.abs(b), 1.0)
        out["chi_relative_delta"] = (a - b).abs() / denom

    out["frequency_mismatch"] = False
    if "frequency_delta" in out.columns:
        out["frequency_mismatch"] = pd.to_numeric(out["frequency_delta"], errors="coerce") > freq_tolerance

    out["allele_mismatch"] = out.get("reference_match", pd.Series("", index=out.index)).eq("allele_mismatch")
    out["chi_p_mismatch"] = out["chi_relative_delta"] > chi_relative_tolerance
    out["p_truncated_flag"] = _as_bool_series(out, "p_truncated") | _as_bool_series(out, "p_was_zero")

    out["triage_flagged"] = (
        out["p_invalid"]
        | out["frequency_mismatch"]
        | out["allele_mismatch"]
        | out["chi_p_mismatch"]
        | out["p_truncated_flag"]
    )
    frequency_component = pd.to_numeric(
        out["frequency_delta"] if "frequency_delta" in out.columns else pd.Series(0, index=out.index),
        errors="coerce",
    ).fillna(0)
    out["risk_score"] = (
        frequency_component
        + pd.to_numeric(out["chi_relative_delta"], errors="coerce").fillna(0)
        + out["p_invalid"].astype(float) * 10
        + out["allele_mismatch"].astype(float) * 5
        + out["p_truncated_flag"].astype(float) * 2
    )
    return out


def _row_sample(df: pd.DataFrame, subset_size: Optional[int], seed: int) -> pd.DataFrame:
    if subset_size is None or subset_size <= 0 or subset_size >= len(df):
        return df.copy().reset_index(drop=True)
    return df.sample(n=subset_size, random_state=seed).reset_index(drop=True)


def _confusion(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_true = y_true.fillna(False).astype(bool)
    y_pred = y_pred.fillna(False).astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    detection = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "detection_rate": detection,
        "false_positive_rate": fpr,
        "precision": precision,
    }


def _case_control_n(row: pd.Series, default_cases: int, default_controls: int) -> tuple[int, int]:
    n_cases = row.get("n_cases")
    n_controls = row.get("n_controls")
    n = row.get("n")
    if pd.notna(n_cases) and n_cases > 0:
        n_cases = int(n_cases)
    elif pd.notna(n) and n > 1:
        n_cases = int(max(1, round(float(n) / 2)))
    else:
        n_cases = default_cases

    if pd.notna(n_controls) and n_controls > 0:
        n_controls = int(n_controls)
    elif pd.notna(n) and n > n_cases:
        n_controls = int(max(1, round(float(n) - n_cases)))
    else:
        n_controls = default_controls
    return n_cases, n_controls


def _summary_re_proxy(df: pd.DataFrame, maf_threshold: float, default_cases: int, default_controls: int) -> pd.DataFrame:
    """
    Scalable summary-stat reverse-engineering proxy.

    Exact REGenOV reconstructs genotype counts from a statistic and control row.
    Public summary stats usually provide only AF and N, so this proxy estimates
    the case allele frequency implied by chi-square under a 1-df allele test and
    compares it with the reported EAF/MAF. It is meant for large-scale triage,
    not as a replacement for exact REGenOV when counts are available.
    """
    out = pd.DataFrame(index=df.index)
    flags = []
    deltas = []
    for _, row in df.iterrows():
        chi = row.get("chi_square")
        eaf = row.get("eaf")
        ref = row.get("matched_ref_eaf")
        if pd.isna(ref):
            ref = row.get("ref_eaf")
        if pd.isna(ref):
            ref = eaf if pd.notna(eaf) else row.get("maf")
        if pd.isna(chi) or pd.isna(eaf) or pd.isna(ref):
            flags.append(True)
            deltas.append(np.nan)
            continue
        n_cases, n_controls = _case_control_n(row, default_cases, default_controls)
        pooled = float(np.clip(ref, 1e-6, 1 - 1e-6))
        variance = pooled * (1 - pooled) * (1 / n_cases + 1 / n_controls)
        implied_delta = math.sqrt(max(float(chi), 0.0) * variance)
        candidates = [float(ref) + implied_delta, float(ref) - implied_delta]
        candidates = [float(np.clip(c, 0.0, 1.0)) for c in candidates]
        delta = min(abs(float(eaf) - c) for c in candidates)
        deltas.append(delta)
        flags.append(delta > maf_threshold)
    out["re_flagged"] = flags
    out["delta_maf"] = deltas
    out["re_mode"] = "proxy"
    return out


def _exact_regenov(
    df: pd.DataFrame,
    maf_threshold: float,
    default_cases: int,
    default_controls: int,
    exact_limit: Optional[int],
) -> pd.DataFrame:
    from regenov.reverse_engineering import validate_single_snp

    rows = df if exact_limit is None else df.head(exact_limit)
    out = pd.DataFrame(False, index=df.index, columns=["re_flagged"])
    out["delta_maf"] = np.nan
    out["re_mode"] = "exact"

    for idx, row in rows.iterrows():
        chi = row.get("chi_square")
        maf = row.get("maf")
        ref = row.get("matched_ref_eaf")
        if pd.isna(ref):
            ref = row.get("ref_eaf")
        if pd.isna(ref):
            ref = row.get("eaf")
        if pd.isna(chi) or pd.isna(maf) or pd.isna(ref):
            out.loc[idx, "re_flagged"] = True
            continue
        n_cases, n_controls = _case_control_n(row, default_cases, default_controls)
        control_row = estimate_hwe_counts(float(ref), n_controls)
        result = validate_single_snp(
            reported_chi2=float(chi),
            true_maf=float(maf),
            control_row=control_row,
            n_cases=n_cases,
            gwas_method_type="chi2",
            decimal_digits=6,
            maf_threshold=maf_threshold,
        )
        out.loc[idx, "re_flagged"] = bool(result["is_flagged"])
        out.loc[idx, "delta_maf"] = result.get("delta_maf")

    if exact_limit is not None and len(df) > exact_limit:
        out.loc[df.index[exact_limit:], "re_flagged"] = False
        out.loc[df.index[exact_limit:], "re_mode"] = "exact_limited"
    return out


def _run_reverse_engineering(
    df: pd.DataFrame,
    mode: str,
    maf_threshold: float,
    default_cases: int,
    default_controls: int,
    exact_limit: Optional[int],
) -> pd.DataFrame:
    if len(df) == 0 or mode == "off":
        return pd.DataFrame({"re_flagged": False, "delta_maf": np.nan, "re_mode": mode}, index=df.index)
    if mode == "proxy":
        return _summary_re_proxy(df, maf_threshold, default_cases, default_controls)
    if mode == "exact":
        return _exact_regenov(df, maf_threshold, default_cases, default_controls, exact_limit)
    raise ValueError("regenov_mode must be one of: proxy, exact, off")


def _run_strategy(
    df: pd.DataFrame,
    strategy: str,
    grey_rate: float,
    config: RealGWASConfig,
) -> tuple[pd.DataFrame, dict]:
    start = time.perf_counter()
    triaged = triage_summary_stats(
        df,
        freq_tolerance=config.freq_tolerance,
        chi_relative_tolerance=config.chi_relative_tolerance,
    )

    if strategy == "full_re":
        re_index = triaged.index
    elif strategy == "selective_re":
        candidates = triaged.loc[~triaged["triage_flagged"]].sort_values("risk_score", ascending=False)
        n_grey = int(math.ceil(len(triaged) * grey_rate))
        re_index = candidates.head(n_grey).index
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    re_results = _run_reverse_engineering(
        triaged.loc[re_index],
        config.regenov_mode,
        config.maf_threshold,
        config.default_cases,
        config.default_controls,
        config.exact_limit,
    )

    triaged["regenov_checked"] = False
    triaged["regenov_flagged"] = False
    triaged["delta_maf"] = np.nan
    if len(re_results):
        triaged.loc[re_results.index, "regenov_checked"] = True
        triaged.loc[re_results.index, "regenov_flagged"] = re_results["re_flagged"].astype(bool)
        triaged.loc[re_results.index, "delta_maf"] = re_results["delta_maf"]

    triaged["final_flagged"] = triaged["triage_flagged"] | triaged["regenov_flagged"]
    elapsed = time.perf_counter() - start
    truth = _as_bool_series(triaged, "is_corrupted")
    metrics = _confusion(truth, triaged["final_flagged"])
    metrics.update(
        {
            "strategy": strategy,
            "grey_rate": grey_rate,
            "n_snps": int(len(triaged)),
            "regenov_snps": int(triaged["regenov_checked"].sum()),
            "triage_flagged": int(triaged["triage_flagged"].sum()),
            "final_flagged": int(triaged["final_flagged"].sum()),
            "flagged_rate": float(triaged["final_flagged"].mean()) if len(triaged) else 0.0,
            "runtime_seconds": elapsed,
            "memory_mb": _memory_mb(),
            "regenov_mode": config.regenov_mode,
        }
    )
    return triaged, metrics


def run_real_gwas_experiment(config: RealGWASConfig | None = None, **kwargs) -> dict:
    """Run ingestion, harmonization, corruptions, scalability, QC exports, plots."""
    if config is None:
        config = RealGWASConfig(**kwargs)
    output = Path(config.output_dir)
    metrics_dir = output / "metrics"
    harmonized_dir = output / "harmonized"
    qc_dir = output / "qc_exports"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    harmonized_dir.mkdir(parents=True, exist_ok=True)

    sumstats = read_sumstats(
        config.sumstats_path,
        provider=config.provider,
        chunksize=config.chunksize,
        max_rows=config.max_rows,
    )
    reference = None
    if config.reference_af_path:
        reference = read_reference_af(
            config.reference_af_path,
            provider=config.reference_provider,
            chunksize=config.chunksize,
        )
    harmonized = harmonize_sumstats(
        sumstats,
        reference_af=reference,
        freq_tolerance=config.freq_tolerance,
    )
    base = harmonized.data
    base.to_csv(harmonized_dir / "harmonized_clean.tsv.gz", sep="\t", index=False, compression="gzip")
    with open(metrics_dir / "harmonization_report.json", "w", encoding="utf-8") as handle:
        json.dump(harmonized.report, handle, indent=2)

    all_metrics: list[dict] = []
    seen_full = False
    for subset_size in config.subset_sizes:
        if subset_size is None:
            requested_label = "full"
            if seen_full:
                continue
            seen_full = True
        else:
            requested_label = str(subset_size)
            if subset_size >= len(base):
                if seen_full:
                    continue
                seen_full = True
                requested_label = f"{subset_size}_as_full"

        clean_subset = _row_sample(base, subset_size, config.seed)
        for corruption in config.corruptions:
            digest = hashlib.sha256(f"{requested_label}:{corruption}:{config.seed}".encode("utf-8")).hexdigest()
            corrupt_seed = config.seed + int(digest[:8], 16) % 100_000
            if corruption == "uniform_chi_square_inflation":
                experiment_df = apply_corruption(
                    clean_subset,
                    corruption,
                    fraction=config.corruption_fraction,
                    seed=corrupt_seed,
                    factor=1.25,
                )
            elif corruption == "p_value_truncation":
                experiment_df = apply_corruption(
                    clean_subset,
                    corruption,
                    fraction=config.corruption_fraction,
                    seed=corrupt_seed,
                    decimals=3,
                )
            else:
                experiment_df = apply_corruption(
                    clean_subset,
                    corruption,
                    fraction=config.corruption_fraction,
                    seed=corrupt_seed,
                )

            if config.export_qc:
                export_prefix = f"subset_{requested_label}.{corruption}"
                export_qc_formats(experiment_df, qc_dir, export_prefix)

            strategies = [("full_re", 1.0)] + [("selective_re", float(rate)) for rate in config.grey_rates]
            for strategy, grey_rate in strategies:
                _, metrics = _run_strategy(experiment_df, strategy, grey_rate, config)
                metrics.update(
                    {
                        "subset_size": requested_label,
                        "requested_subset_size": requested_label,
                        "corruption_type": corruption,
                        "corruption_fraction": config.corruption_fraction if corruption != "none" else 0.0,
                        "sumstats_path": str(config.sumstats_path),
                        "reference_af_path": str(config.reference_af_path) if config.reference_af_path else "",
                    }
                )
                all_metrics.append(metrics)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = metrics_dir / "real_gwas_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    plot_paths: list[Path] = []
    if config.make_plots:
        from .plotting import plot_real_gwas_metrics

        plot_paths = plot_real_gwas_metrics(metrics_path, output / "figures")

    return {
        "metrics_csv": metrics_path,
        "harmonized_clean": harmonized_dir / "harmonized_clean.tsv.gz",
        "harmonization_report": metrics_dir / "harmonization_report.json",
        "plot_paths": plot_paths,
        "qc_dir": qc_dir if config.export_qc else None,
    }
