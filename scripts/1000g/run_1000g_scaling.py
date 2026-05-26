#!/usr/bin/env python3
"""Run SNP-subset runtime/scalability benchmarks on the prepared 1000G matrix."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_genotype.stre_benchmark import (  # noqa: E402
    GenotypeSTREConfig,
    _apply_rr,
    _chi2_from_p_df2,
    _confusion,
    _select_reported,
    _stage2_triage,
    _stage3_exact_or_proxy,
    corrupt_summary,
    run_gwas,
    simulated_phenotype,
)


DEFAULT_CORRUPTIONS = (
    "clean",
    "uniform_chi_square_shift",
    "allele_flip",
    "stat_perturbation",
    "maf_stat_mismatch",
    "row_swap",
)


def _floats(value: str) -> list[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def _ints(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _strings(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _memory_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def _conf_dict(prefix: str, conf: dict) -> dict:
    return {f"{prefix}_{key}": value for key, value in conf.items()}


def run_subset(
    matrix: np.ndarray,
    variants: pd.DataFrame,
    labels: np.ndarray,
    snp_count: int,
    epsilons: list[float],
    seeds: list[int],
    corruptions: list[str],
    output_dir: Path,
    args: argparse.Namespace,
) -> list[dict]:
    n_snps = min(int(snp_count), matrix.shape[1])
    subset = matrix[:, :n_snps]
    subset_variants = variants.iloc[:n_snps].copy().reset_index(drop=True)
    subset_variants["variant_index"] = np.arange(len(subset_variants))
    case_matrix = subset[labels == 1]
    control_matrix = subset[labels == 0]

    baseline_start = time.perf_counter()
    baseline = run_gwas(case_matrix, control_matrix, subset_variants)
    baseline_runtime = time.perf_counter() - baseline_start
    reported_clean = _select_reported(baseline, args.alpha, args.top_k, args.min_reported)

    summary_dir = output_dir / "scaling_summaries" / f"{n_snps}snp"
    summary_dir.mkdir(parents=True, exist_ok=True)
    reported_clean.to_csv(summary_dir / "reported_clean.tsv.gz", sep="\t", index=False, compression="gzip")

    rows: list[dict] = []
    clean_set = set(reported_clean["variant_index"].tolist())
    for seed in seeds:
        for epsilon in epsilons:
            stage1_start = time.perf_counter()
            dp_case = _apply_rr(case_matrix, float(epsilon), int(seed))
            stage1_runtime = time.perf_counter() - stage1_start

            dp_gwas_start = time.perf_counter()
            dp_summary = run_gwas(dp_case, control_matrix, subset_variants)
            dp_gwas_runtime = time.perf_counter() - dp_gwas_start
            dp_top = set(_select_reported(dp_summary, args.dp_alpha, args.top_k, args.min_reported)["variant_index"].tolist())
            retention_rate = len(clean_set & dp_top) / max(len(clean_set), 1)

            config = GenotypeSTREConfig(
                genotype_matrix=args.genotype_matrix,
                variants_tsv=args.variants,
                samples_tsv=args.samples,
                output_dir=str(output_dir),
                phenotype_mode="simulated",
                alpha=args.alpha,
                top_k=args.top_k,
                min_reported=args.min_reported,
                epsilons=[epsilon],
                t_values=[args.T],
                seeds=[seed],
                corruptions=corruptions,
                corruption_fraction=args.corruption_fraction,
                chi_square_shift_factor=args.chi_square_shift_factor,
                re_mode=args.re_mode,
                maf_threshold=args.maf_threshold,
                summary_consistency_tol=args.summary_consistency_tol,
                dp_alpha=args.dp_alpha,
            )

            for corruption in corruptions:
                reported = corrupt_summary(
                    reported_clean,
                    corruption,
                    args.corruption_fraction,
                    int(seed) + 1009,
                    chi_square_shift_factor=args.chi_square_shift_factor,
                )
                stage2_start = time.perf_counter()
                triaged = _stage2_triage(reported, dp_summary, float(epsilon), config)
                grey = triaged[triaged["stage2_grey"]].sort_values("risk_score", ascending=False)
                grey_for_re = grey.head(args.T).copy()
                stage2_runtime = time.perf_counter() - stage2_start

                stage3_start = time.perf_counter()
                re_results = _stage3_exact_or_proxy(grey_for_re, args.maf_threshold, args.re_mode)
                stage3_runtime = time.perf_counter() - stage3_start

                triaged["stage3_flag"] = False
                if len(re_results):
                    triaged.loc[re_results.index, "stage3_flag"] = re_results["stage3_flag"].astype(bool).to_numpy()
                triaged["final_flag"] = triaged["direct_flag"] | triaged["stage3_flag"]
                conf = _confusion(triaged["is_corrupted"], triaged["final_flag"])
                rows.append(
                    {
                        **conf,
                        "snp_count_requested": int(snp_count),
                        "snps_before_subset_filter": int(matrix.shape[1]),
                        "snps_after_qc": int(n_snps),
                        "n_individuals": int(subset.shape[0]),
                        "n_cases": int(case_matrix.shape[0]),
                        "n_controls": int(control_matrix.shape[0]),
                        "reported_snps": int(len(reported)),
                        "epsilon": float(epsilon),
                        "T": int(args.T),
                        "seed": int(seed),
                        "corruption_type": corruption,
                        "corruption_fraction": 0.0 if corruption == "clean" else args.corruption_fraction,
                        "corruption_magnitude": 0.0 if corruption == "clean" else float(triaged.loc[triaged["is_corrupted"], "corruption_magnitude"].mean()),
                        "corrupted_snp_count": int(triaged["is_corrupted"].sum()),
                        "clean_false_positive_count": int(conf["fp"]) if corruption == "clean" else 0,
                        "grey_set_count": int(len(grey)),
                        "grey_set_percentage": float(len(grey) / max(len(reported), 1)),
                        "trusted_count": int(triaged["stage2_trusted"].sum()),
                        "trusted_percentage": float(triaged["stage2_trusted"].sum() / max(len(reported), 1)),
                        "flagged_percentage": float(triaged["final_flag"].sum() / max(len(reported), 1)),
                        "re_invocation_count": int(len(grey_for_re)),
                        "snp_retention_rate": float(retention_rate),
                        "runtime_baseline_gwas_seconds": baseline_runtime,
                        "runtime_stage1_seconds": stage1_runtime,
                        "runtime_dp_gwas_seconds": dp_gwas_runtime,
                        "runtime_stage2_seconds": stage2_runtime,
                        "runtime_stage3_seconds": stage3_runtime,
                        "runtime_total_seconds": stage1_runtime + dp_gwas_runtime + stage2_runtime + stage3_runtime,
                        "memory_mb": _memory_mb(),
                        "re_mode": args.re_mode,
                    }
                )
    return rows


def aggregate_scaling(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (snp_count, epsilon), group in raw.groupby(["snps_after_qc", "epsilon"]):
        clean = group[group["corruption_type"] == "clean"]
        corr = group[group["corruption_type"] != "clean"]
        conf_cols = ["tp", "fp", "tn", "fn"]
        sums = corr[conf_cols].sum()
        precision = sums["tp"] / (sums["tp"] + sums["fp"]) if (sums["tp"] + sums["fp"]) else np.nan
        recall = sums["tp"] / (sums["tp"] + sums["fn"]) if (sums["tp"] + sums["fn"]) else np.nan
        fpr = sums["fp"] / (sums["fp"] + sums["tn"]) if (sums["fp"] + sums["tn"]) else np.nan
        rows.append(
            {
                "snp_count": int(snp_count),
                "epsilon": float(epsilon),
                "n_runs": int(len(group)),
                "n_individuals": int(group["n_individuals"].iloc[0]),
                "n_cases": int(group["n_cases"].iloc[0]),
                "n_controls": int(group["n_controls"].iloc[0]),
                "snps_before_subset_filter": int(group["snps_before_subset_filter"].iloc[0]),
                "snps_after_qc": int(snp_count),
                "reported_snps_mean": group["reported_snps"].mean(),
                "corrupted_snp_count_mean": corr["corrupted_snp_count"].mean(),
                "tp": int(sums["tp"]),
                "fp": int(sums["fp"]),
                "tn": int(sums["tn"]),
                "fn": int(sums["fn"]),
                "precision": precision,
                "recall": recall,
                "fpr": fpr,
                "fnr": 1 - recall if pd.notna(recall) else np.nan,
                "clean_fpr": clean["fpr"].mean(),
                "clean_false_positive_count": int(clean["clean_false_positive_count"].sum()),
                "grey_set_percentage": group["grey_set_percentage"].mean(),
                "re_invocation_count": group["re_invocation_count"].mean(),
                "snp_retention_rate": group["snp_retention_rate"].mean(),
                "runtime_baseline_gwas_seconds": group["runtime_baseline_gwas_seconds"].mean(),
                "runtime_stage1_seconds": group["runtime_stage1_seconds"].mean(),
                "runtime_dp_gwas_seconds": group["runtime_dp_gwas_seconds"].mean(),
                "runtime_stage2_seconds": group["runtime_stage2_seconds"].mean(),
                "runtime_stage3_seconds": group["runtime_stage3_seconds"].mean(),
                "runtime_total_seconds": group["runtime_total_seconds"].mean(),
                "memory_mb": group["memory_mb"].max(),
                "re_mode": group["re_mode"].iloc[0],
            }
        )
    return pd.DataFrame(rows).sort_values(["snp_count", "epsilon"])


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genotype-matrix", default="data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.genotypes.npy")
    p.add_argument("--variants", default="data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.variants.tsv")
    p.add_argument("--samples", default="data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.samples.tsv")
    p.add_argument("--output", default="outputs/1000g_stre_medium")
    p.add_argument("--snp-counts", default="5000,10000,20000,50000")
    p.add_argument("--epsilons", default="0.1,1.0,5.0")
    p.add_argument("--seeds", default="11,22,33")
    p.add_argument("--corruptions", default=",".join(DEFAULT_CORRUPTIONS))
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--n-causal", type=int, default=20)
    p.add_argument("--causal-beta", type=float, default=0.8)
    p.add_argument("--target-prevalence", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=5e-8)
    p.add_argument("--top-k", type=int, default=500)
    p.add_argument("--min-reported", type=int, default=50)
    p.add_argument("--dp-alpha", type=float, default=0.05)
    p.add_argument("--corruption-fraction", type=float, default=0.10)
    p.add_argument("--chi-square-shift-factor", type=float, default=1.30)
    p.add_argument("--maf-threshold", type=float, default=0.15)
    p.add_argument("--summary-consistency-tol", type=float, default=0.20)
    p.add_argument("--re-mode", choices=["proxy", "exact", "off"], default="proxy")
    return p


def main() -> int:
    args = parser().parse_args()
    output = Path(args.output)
    metrics_dir = output / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    matrix = np.load(args.genotype_matrix)
    variants = pd.read_csv(args.variants, sep="\t")
    labels, phenotype = simulated_phenotype(
        matrix,
        n_causal=args.n_causal,
        beta_scale=args.causal_beta,
        prevalence=args.target_prevalence,
        seed=_ints(args.seeds)[0],
    )
    warm_n = min(1_000, matrix.shape[1])
    warm_variants = variants.iloc[:warm_n].copy().reset_index(drop=True)
    warm_variants["variant_index"] = np.arange(len(warm_variants))
    warm_case = matrix[labels == 1, :warm_n]
    warm_control = matrix[labels == 0, :warm_n]
    _ = run_gwas(warm_case, warm_control, warm_variants)
    _ = _apply_rr(warm_case, 1.0, _ints(args.seeds)[0])
    rows: list[dict] = []
    for snp_count in _ints(args.snp_counts):
        print(f"Running scaling subset: {snp_count} SNPs")
        rows.extend(
            run_subset(
                matrix=matrix,
                variants=variants,
                labels=labels,
                snp_count=snp_count,
                epsilons=_floats(args.epsilons),
                seeds=_ints(args.seeds),
                corruptions=_strings(args.corruptions),
                output_dir=output,
                args=args,
            )
        )

    raw = pd.DataFrame(rows)
    raw_path = metrics_dir / "runtime_scaling_raw.csv"
    agg_path = metrics_dir / "runtime_scaling.csv"
    raw.to_csv(raw_path, index=False)
    aggregate_scaling(raw).to_csv(agg_path, index=False)
    metadata = {
        "phenotype_mode": "simulated",
        "phenotype_source": "Labels generated once on the full 50,000-SNP matrix and reused for all SNP subsets.",
        "causal_indices": phenotype.get("causal_indices", []),
        "causal_effects": phenotype.get("causal_effects", []),
        "snp_counts": _ints(args.snp_counts),
        "epsilons": _floats(args.epsilons),
        "seeds": _ints(args.seeds),
        "T": args.T,
        "corruptions": _strings(args.corruptions),
        "stage3_mode": args.re_mode,
    }
    (metrics_dir / "runtime_scaling_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {raw_path}")
    print(f"Wrote {agg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
