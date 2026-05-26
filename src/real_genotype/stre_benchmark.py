"""Full STRE benchmark on real 1000 Genomes genotype matrices."""

from __future__ import annotations

import json
import math
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Iterable, Optional

import numpy as np
import pandas as pd

_STD_NORMAL = NormalDist()

DEFAULT_EPSILONS = (0.1, 0.5, 1.0, 5.0)
DEFAULT_T_VALUES = (100, 500)
DEFAULT_SEEDS = (11, 22, 33)
DEFAULT_CORRUPTIONS = (
    "clean",
    "stat_perturbation",
    "uniform_chi_square_shift",
    "row_swap",
    "maf_stat_mismatch",
    "allele_flip",
)


@dataclass
class GenotypeSTREConfig:
    genotype_matrix: str | Path
    variants_tsv: str | Path
    samples_tsv: str | Path
    output_dir: str | Path = "outputs/1000g_stre"
    phenotype_mode: str = "simulated"  # simulated or population
    case_superpop: str = "EUR"
    control_superpop: str = "AFR"
    n_causal: int = 20
    causal_beta: float = 0.8
    target_prevalence: float = 0.5
    alpha: float = 5e-8
    top_k: int = 200
    min_reported: int = 50
    epsilons: Iterable[float] = field(default_factory=lambda: DEFAULT_EPSILONS)
    t_values: Iterable[int] = field(default_factory=lambda: DEFAULT_T_VALUES)
    seeds: Iterable[int] = field(default_factory=lambda: DEFAULT_SEEDS)
    corruptions: Iterable[str] = field(default_factory=lambda: DEFAULT_CORRUPTIONS)
    corruption_fraction: float = 0.10
    chi_square_shift_factor: float = 1.20
    re_mode: str = "proxy"  # proxy, exact, off
    maf_threshold: float = 0.15
    summary_consistency_tol: float = 0.20
    dp_alpha: float = 0.05
    run_mia: bool = False


def _memory_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def _p_from_chi2_df2(x: np.ndarray | float) -> np.ndarray | float:
    return np.exp(-np.asarray(x) / 2.0)


def _p_from_chi2_df1(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(x)
    return np.vectorize(lambda value: math.erfc(math.sqrt(max(float(value), 0.0) / 2.0)))(arr)


def _chi2_from_p_df2(p: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(p, dtype=float)
    arr = np.clip(arr, np.nextafter(0, 1), 1.0)
    return -2.0 * np.log(arr)


def _chi2_from_p_df1(p: float) -> float:
    p = min(1.0, max(float(np.nextafter(0, 1)), float(p)))
    q = min(float(np.nextafter(1, 0)), max(float(np.nextafter(0, 1)), 1.0 - p / 2.0))
    z = _STD_NORMAL.inv_cdf(q)
    return z * z


def _genotype_counts(matrix: np.ndarray) -> np.ndarray:
    counts = np.zeros((matrix.shape[1], 3), dtype=np.int32)
    for value in (0, 1, 2):
        counts[:, value] = (matrix == value).sum(axis=0)
    return counts


def _chi2_counts(case_counts: np.ndarray, control_counts: np.ndarray) -> np.ndarray:
    table = np.stack([case_counts, control_counts], axis=1).astype(float)
    row_sum = table.sum(axis=2, keepdims=True)
    col_sum = table.sum(axis=1, keepdims=True)
    total = table.sum(axis=(1, 2), keepdims=True)
    expected = row_sum * col_sum / np.maximum(total, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = ((table - expected) ** 2 / expected).sum(axis=(1, 2))
    chi[~np.isfinite(chi)] = 0.0
    return chi


def _allele_stats(case_counts: np.ndarray, control_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    case_alt = case_counts[:, 1] + 2 * case_counts[:, 2]
    ctrl_alt = control_counts[:, 1] + 2 * control_counts[:, 2]
    case_ref = 2 * case_counts.sum(axis=1) - case_alt
    ctrl_ref = 2 * control_counts.sum(axis=1) - ctrl_alt
    a = case_alt + 0.5
    b = case_ref + 0.5
    c = ctrl_alt + 0.5
    d = ctrl_ref + 0.5
    odds_ratio = (a * d) / (b * c)
    beta = np.log(odds_ratio)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    allele_chi = (beta / se) ** 2
    return odds_ratio, beta, se, allele_chi


def run_gwas(case_matrix: np.ndarray, control_matrix: np.ndarray, variants: pd.DataFrame) -> pd.DataFrame:
    case_counts = _genotype_counts(case_matrix)
    control_counts = _genotype_counts(control_matrix)
    chi = _chi2_counts(case_counts, control_counts)
    p = _p_from_chi2_df2(chi)
    odds_ratio, beta, se, allele_chi = _allele_stats(case_counts, control_counts)
    all_counts = case_counts + control_counts
    eaf = (all_counts[:, 1] + 2 * all_counts[:, 2]) / (2.0 * np.maximum(all_counts.sum(axis=1), 1))
    out = variants[["variant_index", "rsid", "chr", "pos", "effect_allele", "other_allele"]].copy()
    out["chi_square"] = chi
    out["p"] = p
    out["odds_ratio"] = odds_ratio
    out["beta"] = beta
    out["se"] = se
    out["allele_chi_square"] = allele_chi
    out["allele_p"] = _p_from_chi2_df1(allele_chi)
    out["eaf"] = eaf
    out["maf"] = np.minimum(eaf, 1 - eaf)
    out["n_case"] = case_matrix.shape[0]
    out["n_control"] = control_matrix.shape[0]
    out["case_count_0"] = case_counts[:, 0]
    out["case_count_1"] = case_counts[:, 1]
    out["case_count_2"] = case_counts[:, 2]
    out["control_count_0"] = control_counts[:, 0]
    out["control_count_1"] = control_counts[:, 1]
    out["control_count_2"] = control_counts[:, 2]
    return out


def simulated_phenotype(matrix: np.ndarray, n_causal: int, beta_scale: float, prevalence: float, seed: int) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    n_snps = matrix.shape[1]
    causal = rng.choice(n_snps, size=min(n_causal, n_snps), replace=False)
    effects = rng.normal(loc=beta_scale, scale=beta_scale / 4.0, size=len(causal))
    effects *= rng.choice([-1, 1], size=len(causal))
    prs = matrix[:, causal].astype(float) @ effects
    prs = (prs - prs.mean()) / (prs.std() + 1e-8)
    intercept = math.log(prevalence / (1 - prevalence))
    prob = 1.0 / (1.0 + np.exp(-(intercept + prs)))
    labels = rng.binomial(1, prob).astype(int)
    if labels.sum() < 10 or (1 - labels).sum() < 10:
        threshold = np.quantile(prs, 1 - prevalence)
        labels = (prs >= threshold).astype(int)
    return labels, {"causal_indices": causal.tolist(), "causal_effects": effects.tolist()}


def population_label_phenotype(samples: pd.DataFrame, case_superpop: str, control_superpop: str) -> tuple[np.ndarray, np.ndarray]:
    case = samples["super_pop"].str.upper() == case_superpop.upper()
    control = samples["super_pop"].str.upper() == control_superpop.upper()
    keep = (case | control).to_numpy()
    labels = case.loc[keep].astype(int).to_numpy()
    return keep, labels


def _select_reported(summary: pd.DataFrame, alpha: float, top_k: int, min_reported: int) -> pd.DataFrame:
    sig = summary[summary["p"] <= alpha].copy()
    if len(sig) >= min_reported:
        return sig.sort_values("p").head(max(len(sig), top_k)).copy()
    return summary.sort_values("p").head(top_k).copy()


def _apply_rr(case_matrix: np.ndarray, epsilon: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p_keep = np.exp(epsilon) / (np.exp(epsilon) + 2.0)
    keep = rng.random(case_matrix.shape) < p_keep
    choices = rng.integers(0, 2, size=case_matrix.shape)
    replacement = np.where(choices >= case_matrix, choices + 1, choices)
    return np.where(keep, case_matrix, replacement).astype(np.int8)


def corrupt_summary(
    summary: pd.DataFrame,
    corruption: str,
    fraction: float,
    seed: int,
    chi_square_shift_factor: float = 1.20,
) -> pd.DataFrame:
    out = summary.copy().reset_index(drop=True)
    out["is_corrupted"] = False
    out["corruption_type"] = "clean"
    out["corruption_magnitude"] = 0.0
    out["corruption_applied_to"] = "reported_set_R"
    out["row_swap_scope"] = "not_applicable"
    if corruption in {"clean", "none"} or len(out) == 0:
        return out
    rng = np.random.default_rng(seed)
    n = max(1, int(round(len(out) * fraction)))
    idx = rng.choice(out.index.to_numpy(), size=n, replace=False)
    out.loc[idx, "is_corrupted"] = True
    out.loc[idx, "corruption_type"] = corruption
    out.loc[idx, "corruption_magnitude"] = 1.0

    if corruption == "stat_perturbation":
        factor = rng.uniform(0.2, 2.5, size=n)
        out.loc[idx, "corruption_magnitude"] = factor
        out.loc[idx, "chi_square"] = out.loc[idx, "chi_square"].to_numpy() * factor
        out.loc[idx, "allele_chi_square"] = out.loc[idx, "allele_chi_square"].to_numpy() * factor
        out.loc[idx, "p"] = _p_from_chi2_df2(out.loc[idx, "chi_square"].to_numpy())
        out.loc[idx, "allele_p"] = _p_from_chi2_df1(out.loc[idx, "allele_chi_square"].to_numpy())
    elif corruption == "uniform_chi_square_shift":
        out.loc[idx, "corruption_magnitude"] = chi_square_shift_factor
        out.loc[idx, "chi_square"] = out.loc[idx, "chi_square"].to_numpy() * chi_square_shift_factor
        out.loc[idx, "allele_chi_square"] = out.loc[idx, "allele_chi_square"].to_numpy() * chi_square_shift_factor
        out.loc[idx, "p"] = _p_from_chi2_df2(out.loc[idx, "chi_square"].to_numpy())
        out.loc[idx, "allele_p"] = _p_from_chi2_df1(out.loc[idx, "allele_chi_square"].to_numpy())
    elif corruption == "row_swap":
        out.loc[idx, "row_swap_scope"] = "random_within_reported_set_R"
        if len(idx) > 1:
            shuffled = idx.copy()
            rng.shuffle(shuffled)
            cols = ["chi_square", "p", "odds_ratio", "beta", "se", "allele_chi_square", "allele_p"]
            out.loc[idx, cols] = out.loc[shuffled, cols].to_numpy()
    elif corruption == "maf_stat_mismatch":
        if len(idx) > 1:
            shuffled = idx.copy()
            rng.shuffle(shuffled)
            out.loc[idx, ["eaf", "maf"]] = out.loc[shuffled, ["eaf", "maf"]].to_numpy()
    elif corruption == "allele_flip":
        out.loc[idx, "corruption_magnitude"] = 1.0
        old = out.loc[idx, "effect_allele"].copy()
        out.loc[idx, "effect_allele"] = out.loc[idx, "other_allele"].to_numpy()
        out.loc[idx, "other_allele"] = old.to_numpy()
        out.loc[idx, "eaf"] = 1 - out.loc[idx, "eaf"].to_numpy()
        out.loc[idx, "beta"] = -out.loc[idx, "beta"].to_numpy()
        out.loc[idx, "odds_ratio"] = 1 / out.loc[idx, "odds_ratio"].to_numpy()
    else:
        raise ValueError(f"Unknown corruption: {corruption}")
    return out


def _stage2_triage(reported: pd.DataFrame, dp_summary: pd.DataFrame, epsilon: float, config: GenotypeSTREConfig) -> pd.DataFrame:
    merged = reported.merge(
        dp_summary[["variant_index", "chi_square", "p", "eaf", "effect_allele", "other_allele"]],
        on="variant_index",
        how="left",
        suffixes=("", "_dp"),
    )
    expected_p = _p_from_chi2_df2(merged["chi_square"].to_numpy())
    expected_allele_p = _p_from_chi2_df1(merged["allele_chi_square"].to_numpy())
    expected_beta_chi = (merged["beta"].to_numpy(dtype=float) / merged["se"].to_numpy(dtype=float)) ** 2
    allele_chi = merged["allele_chi_square"].to_numpy(dtype=float)
    merged["summary_p_mismatch"] = np.abs(merged["p"].to_numpy() - expected_p) > config.summary_consistency_tol * np.maximum(expected_p, 1e-300)
    merged["allele_p_mismatch"] = np.abs(merged["allele_p"].to_numpy() - expected_allele_p) > config.summary_consistency_tol * np.maximum(expected_allele_p, 1e-300)
    merged["beta_se_mismatch"] = np.abs(allele_chi - expected_beta_chi) > config.summary_consistency_tol * np.maximum(expected_beta_chi, 1.0)
    case_counts = merged[["case_count_0", "case_count_1", "case_count_2"]].to_numpy(dtype=float)
    control_counts = merged[["control_count_0", "control_count_1", "control_count_2"]].to_numpy(dtype=float)
    _, count_beta, count_se, count_allele_chi = _allele_stats(case_counts, control_counts)
    count_eaf = (
        case_counts[:, 1]
        + 2 * case_counts[:, 2]
        + control_counts[:, 1]
        + 2 * control_counts[:, 2]
    ) / (2.0 * np.maximum(case_counts.sum(axis=1) + control_counts.sum(axis=1), 1))
    merged["count_eaf_mismatch"] = np.abs(merged["eaf"].to_numpy(dtype=float) - count_eaf) > 0.01
    merged["count_stat_mismatch"] = np.abs(allele_chi - count_allele_chi) > config.summary_consistency_tol * np.maximum(count_allele_chi, 1.0)
    merged["maf_mismatch"] = np.abs(merged["eaf"].to_numpy() - merged["eaf_dp"].to_numpy()) > max(0.12, 1.0 / (20 * max(epsilon, 0.1)))
    merged["allele_mismatch"] = (
        (merged["effect_allele"] != merged["effect_allele_dp"])
        | (merged["other_allele"] != merged["other_allele_dp"])
    )
    dp_delta = np.abs(merged["chi_square_dp"].to_numpy() - merged["chi_square"].to_numpy()) / np.maximum(merged["chi_square"].to_numpy(), 1.0)
    merged["dp_relative_delta"] = dp_delta
    dp_tol = min(5.0, 1.0 / max(epsilon, 0.1))
    merged["dp_retained"] = merged["p_dp"] <= config.dp_alpha
    merged["direct_flag"] = (
        merged["summary_p_mismatch"]
        | merged["allele_p_mismatch"]
        | merged["beta_se_mismatch"]
        | merged["count_eaf_mismatch"]
        | merged["count_stat_mismatch"]
        | merged["allele_mismatch"]
    )
    merged["stage2_trusted"] = (~merged["direct_flag"]) & merged["dp_retained"] & (merged["dp_relative_delta"] <= dp_tol)
    merged["stage2_grey"] = (~merged["direct_flag"]) & (~merged["stage2_trusted"])
    merged["risk_score"] = (
        merged["dp_relative_delta"].fillna(999)
        + merged["maf_mismatch"].astype(float)
        + merged["summary_p_mismatch"].astype(float) * 3
        + merged["beta_se_mismatch"].astype(float) * 3
        + merged["count_eaf_mismatch"].astype(float) * 3
        + merged["count_stat_mismatch"].astype(float) * 3
        + merged["allele_mismatch"].astype(float) * 5
    )
    return merged


def _stage3_proxy(grey: pd.DataFrame, maf_threshold: float) -> pd.DataFrame:
    out = grey.copy()
    case_n = out["n_case"].to_numpy(dtype=float)
    control_n = out["n_control"].to_numpy(dtype=float)
    ctrl_counts = out[["control_count_0", "control_count_1", "control_count_2"]].to_numpy(dtype=float)
    control_eaf = (ctrl_counts[:, 1] + 2 * ctrl_counts[:, 2]) / (2.0 * np.maximum(ctrl_counts.sum(axis=1), 1))
    variance = np.clip(control_eaf, 1e-6, 1 - 1e-6) * np.clip(1 - control_eaf, 1e-6, 1) * (1 / case_n + 1 / control_n)
    implied_delta = np.sqrt(np.maximum(out["allele_chi_square"].to_numpy(dtype=float), 0) * variance)
    candidate_hi = np.clip(control_eaf + implied_delta, 0, 1)
    candidate_lo = np.clip(control_eaf - implied_delta, 0, 1)
    eaf = out["eaf"].to_numpy(dtype=float)
    out["stage3_delta_maf"] = np.minimum(np.abs(eaf - candidate_hi), np.abs(eaf - candidate_lo))
    out["stage3_flag"] = out["stage3_delta_maf"] > maf_threshold
    out["stage3_mode"] = "proxy"
    return out


def _stage3_exact_or_proxy(grey: pd.DataFrame, maf_threshold: float, mode: str) -> pd.DataFrame:
    if mode in {"off", ""}:
        out = grey.copy()
        out["stage3_delta_maf"] = np.nan
        out["stage3_flag"] = False
        out["stage3_mode"] = "off"
        return out
    if mode == "proxy":
        return _stage3_proxy(grey, maf_threshold)
    if mode != "exact":
        raise ValueError("re_mode must be proxy, exact, or off")
    try:
        from regenov.reverse_engineering import validate_single_snp
    except Exception:
        return _stage3_proxy(grey, maf_threshold)

    rows = []
    for _, row in grey.iterrows():
        control_row = [int(row["control_count_0"]), int(row["control_count_1"]), int(row["control_count_2"])]
        result = validate_single_snp(
            reported_chi2=float(row["chi_square"]),
            true_maf=float(row["maf"]),
            control_row=control_row,
            n_cases=int(row["n_case"]),
            gwas_method_type="chi2",
            decimal_digits=6,
            maf_threshold=maf_threshold,
        )
        item = row.to_dict()
        item["stage3_delta_maf"] = result.get("delta_maf")
        item["stage3_flag"] = bool(result.get("is_flagged"))
        item["stage3_mode"] = "exact"
        rows.append(item)
    return pd.DataFrame(rows)


def _confusion(truth: pd.Series, pred: pd.Series) -> dict:
    truth = truth.astype(bool)
    pred = pred.astype(bool)
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    tn = int((~truth & ~pred).sum())
    fn = int((truth & ~pred).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / max(tp + fp + tn + fn, 1)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "fnr": fnr,
        "accuracy": accuracy,
    }


def _hamming_mia(
    case_matrix: np.ndarray,
    dp_case_matrix: np.ndarray,
    control_matrix: np.ndarray,
    seed: int,
    max_samples: int = 120,
    max_snps: int = 2_000,
) -> float:
    rng = np.random.default_rng(seed)
    n = min(len(case_matrix), len(control_matrix), max_samples)
    if n == 0:
        return float("nan")
    case_idx = rng.choice(len(case_matrix), n, replace=False)
    ctrl_idx = rng.choice(len(control_matrix), n, replace=False)
    if case_matrix.shape[1] > max_snps:
        snp_idx = rng.choice(case_matrix.shape[1], max_snps, replace=False)
        case_view = case_matrix[:, snp_idx]
        control_view = control_matrix[:, snp_idx]
        dp_view = dp_case_matrix[:, snp_idx]
    else:
        case_view = case_matrix
        control_view = control_matrix
        dp_view = dp_case_matrix
    probe = np.vstack([case_view[case_idx], control_view[ctrl_idx]])
    labels = np.array([1] * n + [0] * n)
    distances = np.abs(probe[:, None, :] - dp_view[None, :, :]).mean(axis=2).min(axis=1)
    threshold = np.median(distances)
    pred = distances <= threshold
    return float((pred == labels).mean())


def _write_svg_bar(path: Path, title: str, labels: list[str], values: list[float], ylabel: str) -> None:
    width, height = 900, 420
    margin = 60
    max_v = max(values) if values else 1.0
    max_v = max(max_v, 1e-9)
    bars = []
    n = max(len(values), 1)
    bar_w = (width - 2 * margin) / n * 0.7
    for i, (label, value) in enumerate(zip(labels, values)):
        x = margin + i * (width - 2 * margin) / n + bar_w * 0.15
        h = (height - 2 * margin) * value / max_v
        y = height - margin - h
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="#4C78A8"/>')
        bars.append(f'<text x="{x + bar_w / 2:.1f}" y="{height - 25}" text-anchor="middle" font-size="11">{label}</text>')
    svg = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
            f'<text x="{width/2}" y="28" text-anchor="middle" font-size="18">{title}</text>',
            f'<text x="20" y="{height/2}" transform="rotate(-90 20,{height/2})" text-anchor="middle" font-size="13">{ylabel}</text>',
            f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="black"/>',
            f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="black"/>',
            *bars,
            "</svg>",
        ]
    )
    path.write_text(svg, encoding="utf-8")


def _write_outputs(metrics: pd.DataFrame, output_dir: Path, manuscript_summary: str) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    if not metrics.empty:
        by_eps = metrics.groupby("epsilon")["recall"].mean().reset_index()
        _write_svg_bar(
            figures / "recall_by_epsilon.svg",
            "Mean Detection Recall by Epsilon",
            [str(x) for x in by_eps["epsilon"]],
            by_eps["recall"].tolist(),
            "Recall",
        )
        by_eps_rt = metrics.groupby("epsilon")["runtime_total_seconds"].mean().reset_index()
        _write_svg_bar(
            figures / "runtime_by_epsilon.svg",
            "Mean Runtime by Epsilon",
            [str(x) for x in by_eps_rt["epsilon"]],
            by_eps_rt["runtime_total_seconds"].tolist(),
            "Seconds",
        )
    readme = output_dir / "README.md"
    readme.write_text(manuscript_summary, encoding="utf-8")


def run_1000g_stre_experiment(config: GenotypeSTREConfig) -> dict:
    started_total = time.perf_counter()
    output = Path(config.output_dir)
    metrics_dir = output / "metrics"
    summary_dir = output / "summaries"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    matrix = np.load(config.genotype_matrix)
    variants = pd.read_csv(config.variants_tsv, sep="\t")
    samples = pd.read_csv(config.samples_tsv, sep="\t")

    if config.phenotype_mode == "population":
        keep, labels = population_label_phenotype(samples, config.case_superpop, config.control_superpop)
        matrix = matrix[keep]
        samples = samples.loc[keep].reset_index(drop=True)
        phenotype_meta = {"mode": "population", "case_superpop": config.case_superpop, "control_superpop": config.control_superpop}
    elif config.phenotype_mode == "simulated":
        labels, phenotype_meta = simulated_phenotype(
            matrix,
            n_causal=config.n_causal,
            beta_scale=config.causal_beta,
            prevalence=config.target_prevalence,
            seed=int(list(config.seeds)[0]),
        )
        phenotype_meta["mode"] = "simulated"
    else:
        raise ValueError("phenotype_mode must be simulated or population")

    case_matrix = matrix[labels == 1]
    control_matrix = matrix[labels == 0]
    if len(case_matrix) == 0 or len(control_matrix) == 0:
        raise RuntimeError("Phenotype construction produced empty case or control group.")

    baseline_start = time.perf_counter()
    baseline = run_gwas(case_matrix, control_matrix, variants)
    baseline_runtime = time.perf_counter() - baseline_start
    reported_clean = _select_reported(baseline, config.alpha, config.top_k, config.min_reported)
    baseline.to_csv(summary_dir / "baseline_all_snps.tsv.gz", sep="\t", index=False, compression="gzip")
    reported_clean.to_csv(summary_dir / "reported_clean.tsv.gz", sep="\t", index=False, compression="gzip")

    rows = []
    for seed in config.seeds:
        for epsilon in config.epsilons:
            stage1_start = time.perf_counter()
            dp_case = _apply_rr(case_matrix, float(epsilon), int(seed))
            stage1_runtime = time.perf_counter() - stage1_start

            dp_gwas_start = time.perf_counter()
            dp_summary = run_gwas(dp_case, control_matrix, variants)
            dp_gwas_runtime = time.perf_counter() - dp_gwas_start
            dp_top = set(_select_reported(dp_summary, config.dp_alpha, config.top_k, config.min_reported)["variant_index"].tolist())
            clean_set = set(reported_clean["variant_index"].tolist())
            retention_rate = len(clean_set & dp_top) / max(len(clean_set), 1)

            mia_accuracy = _hamming_mia(case_matrix, dp_case, control_matrix, int(seed)) if config.run_mia else float("nan")

            for corruption in config.corruptions:
                reported = corrupt_summary(
                    reported_clean,
                    corruption,
                    config.corruption_fraction,
                    int(seed) + 1009,
                    chi_square_shift_factor=config.chi_square_shift_factor,
                )
                reported.to_csv(summary_dir / f"reported_{corruption}_eps{epsilon}_seed{seed}.tsv.gz", sep="\t", index=False, compression="gzip")
                for t_value in config.t_values:
                    stage2_start = time.perf_counter()
                    triaged = _stage2_triage(reported, dp_summary, float(epsilon), config)
                    grey = triaged[triaged["stage2_grey"]].sort_values("risk_score", ascending=False)
                    grey_for_re = grey.head(int(t_value)).copy()
                    stage2_conf = _confusion(triaged["is_corrupted"], triaged["direct_flag"])
                    stage2_runtime = time.perf_counter() - stage2_start

                    re_all_start = time.perf_counter()
                    re_all_results = _stage3_exact_or_proxy(grey, config.maf_threshold, config.re_mode)
                    re_all_runtime = time.perf_counter() - re_all_start
                    triaged["re_all_stage3_flag"] = False
                    if len(re_all_results):
                        triaged.loc[re_all_results.index, "re_all_stage3_flag"] = re_all_results["stage3_flag"].astype(bool).to_numpy()
                    triaged["re_all_final_flag"] = triaged["direct_flag"] | triaged["re_all_stage3_flag"]
                    re_all_conf = _confusion(triaged["is_corrupted"], triaged["re_all_final_flag"])

                    stage3_start = time.perf_counter()
                    re_results = _stage3_exact_or_proxy(grey_for_re, config.maf_threshold, config.re_mode)
                    stage3_runtime = time.perf_counter() - stage3_start

                    triaged["stage3_flag"] = False
                    if len(re_results):
                        triaged.loc[re_results.index, "stage3_flag"] = re_results["stage3_flag"].astype(bool).to_numpy()
                    triaged["final_flag"] = triaged["direct_flag"] | triaged["stage3_flag"]
                    conf = _confusion(triaged["is_corrupted"], triaged["final_flag"])
                    trusted_count = int(triaged["stage2_trusted"].sum())
                    grey_count = int(len(grey))
                    final_flag_count = int(triaged["final_flag"].sum())
                    reported_count = max(int(len(reported)), 1)
                    corrupted_count = int(triaged["is_corrupted"].sum())
                    rows.append(
                        {
                            **conf,
                            "phenotype_mode": config.phenotype_mode,
                            "n_individuals": int(matrix.shape[0]),
                            "n_cases": int(case_matrix.shape[0]),
                            "n_controls": int(control_matrix.shape[0]),
                            "n_snps": int(matrix.shape[1]),
                            "reported_snps": int(len(reported)),
                            "epsilon": float(epsilon),
                            "T": int(t_value),
                            "seed": int(seed),
                            "corruption_type": corruption,
                            "corruption_fraction": 0.0 if corruption in {"clean", "none"} else config.corruption_fraction,
                            "corruption_magnitude": 0.0 if corruption in {"clean", "none"} else float(triaged.loc[triaged["is_corrupted"], "corruption_magnitude"].mean()),
                            "corrupted_snp_count": corrupted_count,
                            "corruption_applied_to": "reported_set_R",
                            "row_swap_scope": "random_within_reported_set_R" if corruption == "row_swap" else "not_applicable",
                            "grey_set_count": grey_count,
                            "grey_set_percentage": float(grey_count / reported_count),
                            "trusted_count": trusted_count,
                            "trusted_percentage": float(trusted_count / reported_count),
                            "re_invocation_count": int(len(grey_for_re)),
                            "direct_flag_count": int(triaged["direct_flag"].sum()),
                            "final_flag_count": final_flag_count,
                            "flagged_percentage": float(final_flag_count / reported_count),
                            "clean_false_positive_count": int(conf["fp"]) if corruption in {"clean", "none"} else 0,
                            "stage2_tp": stage2_conf["tp"],
                            "stage2_fp": stage2_conf["fp"],
                            "stage2_tn": stage2_conf["tn"],
                            "stage2_fn": stage2_conf["fn"],
                            "stage2_precision": stage2_conf["precision"],
                            "stage2_recall": stage2_conf["recall"],
                            "stage2_fpr": stage2_conf["fpr"],
                            "stage2_fnr": stage2_conf["fnr"],
                            "stage2_accuracy": stage2_conf["accuracy"],
                            "re_all_tp": re_all_conf["tp"],
                            "re_all_fp": re_all_conf["fp"],
                            "re_all_tn": re_all_conf["tn"],
                            "re_all_fn": re_all_conf["fn"],
                            "re_all_precision": re_all_conf["precision"],
                            "re_all_recall": re_all_conf["recall"],
                            "re_all_fpr": re_all_conf["fpr"],
                            "re_all_fnr": re_all_conf["fnr"],
                            "re_all_accuracy": re_all_conf["accuracy"],
                            "re_all_invocation_count": int(len(grey)),
                            "re_all_runtime_seconds": re_all_runtime,
                            "snp_retention_rate": float(retention_rate),
                            "runtime_baseline_gwas_seconds": baseline_runtime,
                            "runtime_stage1_seconds": stage1_runtime,
                            "runtime_dp_gwas_seconds": dp_gwas_runtime,
                            "runtime_stage2_seconds": stage2_runtime,
                            "runtime_stage3_seconds": stage3_runtime,
                            "runtime_total_seconds": stage1_runtime + dp_gwas_runtime + stage2_runtime + stage3_runtime,
                            "memory_mb": _memory_mb(),
                            "mia_hamming_accuracy": mia_accuracy,
                            "re_mode": config.re_mode,
                        }
                    )

    metrics = pd.DataFrame(rows)
    metrics_path = metrics_dir / "1000g_stre_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    phenotype_path = output / "phenotype_metadata.json"
    with open(phenotype_path, "w", encoding="utf-8") as handle:
        json.dump(phenotype_meta, handle, indent=2)

    clean = metrics[metrics["corruption_type"] == "clean"]
    corrupted = metrics[metrics["corruption_type"] != "clean"]
    mean_clean_fpr = clean["fpr"].mean() if len(clean) else float("nan")
    mean_recall = corrupted["recall"].mean() if len(corrupted) else float("nan")
    mean_precision = corrupted["precision"].mean() if len(corrupted) else float("nan")
    manuscript_summary = f"""# 1000 Genomes STRE Benchmark

We evaluate full STRE on real individual-level genotype matrices from 1000 Genomes Phase 3 using controlled binary-trait benchmarks. Population-label and simulated phenotypes are used only to create case/control association settings; the experiment evaluates STRE's validation behavior on real genotype structure, not disease discovery.

Input matrix: `{config.genotype_matrix}`

Phenotype mode: `{config.phenotype_mode}`

Individuals: {matrix.shape[0]}
Cases: {case_matrix.shape[0]}
Controls: {control_matrix.shape[0]}
SNPs: {matrix.shape[1]}
Reported SNPs: {len(reported_clean)}

Mean corrupted-run recall: {mean_recall:.3f}
Mean corrupted-run precision: {mean_precision:.3f}
Mean clean-run false positive rate: {mean_clean_fpr:.3f}

Metrics: `metrics/1000g_stre_metrics.csv`
Figures: `figures/`

Important framing: this is not a real disease GWAS and does not support clinical trait-association claims. It is a real-genotype benchmark for STRE validation behavior under controlled pseudo-phenotype and reporting-error settings.
"""
    _write_outputs(metrics, output, manuscript_summary)
    runtime_path = output / "run_metadata.json"
    with open(runtime_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "runtime_seconds": time.perf_counter() - started_total,
                "metrics_path": str(metrics_path),
                "phenotype_path": str(phenotype_path),
                "config": {k: str(v) for k, v in config.__dict__.items()},
            },
            handle,
            indent=2,
        )
    return {"metrics": metrics_path, "readme": output / "README.md", "phenotype_metadata": phenotype_path}
