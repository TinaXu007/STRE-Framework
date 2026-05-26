#!/usr/bin/env python3
"""Run ablation variants for the 1000 Genomes STRE benchmark."""

from __future__ import annotations

import argparse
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


def _row(
    *,
    method: str,
    threshold: float | None,
    flag: pd.Series | np.ndarray,
    truth: pd.Series,
    epsilon: float,
    t_value: int,
    seed: int,
    corruption: str,
    triaged: pd.DataFrame,
    reported_count: int,
    re_invocations: int,
    runtime_stage1: float,
    runtime_dp_gwas: float,
    runtime_stage2: float,
    runtime_stage3: float,
    runtime_total: float,
    snp_retention: float,
    re_all_count: int,
    note: str,
) -> dict:
    conf = _confusion(truth, pd.Series(flag, index=triaged.index))
    grey_count = int(triaged["stage2_grey"].sum()) if "stage2_grey" in triaged else 0
    trusted_count = int(triaged["stage2_trusted"].sum()) if "stage2_trusted" in triaged else 0
    return {
        **conf,
        "method": method,
        "fixed_threshold": threshold,
        "epsilon": float(epsilon),
        "T": int(t_value),
        "seed": int(seed),
        "corruption_type": corruption,
        "reported_snps": int(reported_count),
        "corrupted_snp_count": int(truth.astype(bool).sum()),
        "clean_false_positive_count": int(conf["fp"]) if corruption == "clean" else 0,
        "grey_set_count": grey_count,
        "grey_set_percentage": float(grey_count / max(reported_count, 1)) if "Stage-2" in method or method == "Full STRE" else np.nan,
        "trusted_count": trusted_count,
        "trusted_percentage": float(trusted_count / max(reported_count, 1)) if "Stage-2" in method or method == "Full STRE" else np.nan,
        "flagged_percentage": float(pd.Series(flag).astype(bool).sum() / max(reported_count, 1)),
        "re_invocation_count": int(re_invocations),
        "re_invocation_reduction_vs_re_all": 1.0 - (re_invocations / max(re_all_count, 1)),
        "snp_retention_rate": float(snp_retention),
        "runtime_stage1_seconds": runtime_stage1,
        "runtime_dp_gwas_seconds": runtime_dp_gwas,
        "runtime_stage2_seconds": runtime_stage2,
        "runtime_stage3_seconds": runtime_stage3,
        "runtime_total_seconds": runtime_total,
        "memory_mb": _memory_mb(),
        "note": note,
    }


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, threshold), group in raw.groupby(["method", "fixed_threshold"], dropna=False):
        clean = group[group["corruption_type"] == "clean"]
        corr = group[group["corruption_type"] != "clean"]
        sums = corr[["tp", "fp", "tn", "fn"]].sum()
        precision = sums["tp"] / (sums["tp"] + sums["fp"]) if (sums["tp"] + sums["fp"]) else np.nan
        recall = sums["tp"] / (sums["tp"] + sums["fn"]) if (sums["tp"] + sums["fn"]) else np.nan
        fpr = sums["fp"] / (sums["fp"] + sums["tn"]) if (sums["fp"] + sums["tn"]) else np.nan
        accuracy = (sums["tp"] + sums["tn"]) / max(sums.sum(), 1)
        f1 = 2 * precision * recall / (precision + recall) if pd.notna(precision) and pd.notna(recall) and precision + recall else np.nan
        rows.append(
            {
                "method": method,
                "fixed_threshold": threshold,
                "precision": precision,
                "recall": recall,
                "fpr": fpr,
                "fnr": 1 - recall if pd.notna(recall) else np.nan,
                "detection_accuracy": accuracy,
                "f1": f1,
                "clean_fpr": clean["fpr"].mean(),
                "clean_false_positive_count": int(clean["clean_false_positive_count"].sum()),
                "grey_set_percentage": group["grey_set_percentage"].mean(),
                "trusted_percentage": group["trusted_percentage"].mean(),
                "flagged_percentage": group["flagged_percentage"].mean(),
                "re_invocation_count": group["re_invocation_count"].mean(),
                "re_invocation_reduction_vs_re_all": group["re_invocation_reduction_vs_re_all"].mean(),
                "runtime_stage1_seconds": group["runtime_stage1_seconds"].mean(),
                "runtime_dp_gwas_seconds": group["runtime_dp_gwas_seconds"].mean(),
                "runtime_stage2_seconds": group["runtime_stage2_seconds"].mean(),
                "runtime_stage3_seconds": group["runtime_stage3_seconds"].mean(),
                "runtime_total_seconds": group["runtime_total_seconds"].mean(),
                "snp_retention_rate": group["snp_retention_rate"].mean(),
                "reported_snps": int(group["reported_snps"].iloc[0]),
                "corrupted_snp_count_mean": corr["corrupted_snp_count"].mean(),
                "note": group["note"].iloc[0],
            }
        )
    out = pd.DataFrame(rows)
    fixed = out[out["method"] == "PROVGEN + fixed threshold"].copy()
    if len(fixed):
        best_idx = fixed.sort_values(["f1", "clean_fpr"], ascending=[False, True]).index[0]
        out["selected_for_main_ablation_plot"] = False
        out.loc[best_idx, "selected_for_main_ablation_plot"] = True
        out.loc[out["method"].isin(["PROVGEN-only", "Stage-2-only", "Proxy-RE-all", "Full STRE"]), "selected_for_main_ablation_plot"] = True
    else:
        out["selected_for_main_ablation_plot"] = True
    return out.sort_values(["method", "fixed_threshold"], na_position="last")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--genotype-matrix", default="data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.genotypes.npy")
    p.add_argument("--variants", default="data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.variants.tsv")
    p.add_argument("--samples", default="data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.samples.tsv")
    p.add_argument("--output", default="outputs/1000g_stre_medium")
    p.add_argument("--epsilons", default="0.01,0.05,0.1,0.5,1.0,5.0,10.0")
    p.add_argument("--seeds", default="11,22,33")
    p.add_argument("--corruptions", default=",".join(DEFAULT_CORRUPTIONS))
    p.add_argument("--fixed-thresholds", default="0.10,0.20,0.30")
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
    labels, _ = simulated_phenotype(
        matrix,
        n_causal=args.n_causal,
        beta_scale=args.causal_beta,
        prevalence=args.target_prevalence,
        seed=_ints(args.seeds)[0],
    )
    warm_n = min(1_000, matrix.shape[1])
    warm_variants = variants.iloc[:warm_n].copy().reset_index(drop=True)
    warm_variants["variant_index"] = np.arange(len(warm_variants))
    _ = run_gwas(matrix[labels == 1, :warm_n], matrix[labels == 0, :warm_n], warm_variants)
    _ = _apply_rr(matrix[labels == 1, :warm_n], 1.0, _ints(args.seeds)[0])
    case_matrix = matrix[labels == 1]
    control_matrix = matrix[labels == 0]

    baseline_start = time.perf_counter()
    baseline = run_gwas(case_matrix, control_matrix, variants)
    baseline_runtime = time.perf_counter() - baseline_start
    reported_clean = _select_reported(baseline, args.alpha, args.top_k, args.min_reported)
    clean_set = set(reported_clean["variant_index"].tolist())

    rows: list[dict] = []
    for seed in _ints(args.seeds):
        for epsilon in _floats(args.epsilons):
            print(f"Ablation epsilon={epsilon}, seed={seed}")
            stage1_start = time.perf_counter()
            dp_case = _apply_rr(case_matrix, float(epsilon), int(seed))
            stage1_runtime = time.perf_counter() - stage1_start

            dp_gwas_start = time.perf_counter()
            dp_summary = run_gwas(dp_case, control_matrix, variants)
            dp_gwas_runtime = time.perf_counter() - dp_gwas_start
            dp_top = set(_select_reported(dp_summary, args.dp_alpha, args.top_k, args.min_reported)["variant_index"].tolist())
            retention_rate = len(clean_set & dp_top) / max(len(clean_set), 1)

            config = GenotypeSTREConfig(
                genotype_matrix=args.genotype_matrix,
                variants_tsv=args.variants,
                samples_tsv=args.samples,
                output_dir=str(output),
                phenotype_mode="simulated",
                alpha=args.alpha,
                top_k=args.top_k,
                min_reported=args.min_reported,
                epsilons=[epsilon],
                t_values=[args.T],
                seeds=[seed],
                corruptions=_strings(args.corruptions),
                corruption_fraction=args.corruption_fraction,
                chi_square_shift_factor=args.chi_square_shift_factor,
                re_mode=args.re_mode,
                maf_threshold=args.maf_threshold,
                summary_consistency_tol=args.summary_consistency_tol,
                dp_alpha=args.dp_alpha,
            )

            for corruption in _strings(args.corruptions):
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
                stage2_runtime = time.perf_counter() - stage2_start
                re_all_count = len(triaged)
                truth = triaged["is_corrupted"]

                dp_only_flag = ~triaged["dp_retained"]
                rows.append(
                    _row(
                        method="PROVGEN-only",
                        threshold=None,
                        flag=dp_only_flag,
                        truth=truth,
                        epsilon=epsilon,
                        t_value=args.T,
                        seed=seed,
                        corruption=corruption,
                        triaged=triaged,
                        reported_count=len(triaged),
                        re_invocations=0,
                        runtime_stage1=stage1_runtime,
                        runtime_dp_gwas=dp_gwas_runtime,
                        runtime_stage2=0.0,
                        runtime_stage3=0.0,
                        runtime_total=stage1_runtime + dp_gwas_runtime,
                        snp_retention=retention_rate,
                        re_all_count=re_all_count,
                        note="Stage 1 only; SNPs are flagged when DP-reproduced significance is not retained.",
                    )
                )

                for threshold in _floats(args.fixed_thresholds):
                    fixed_flag = triaged["dp_relative_delta"] > threshold
                    rows.append(
                        _row(
                            method="PROVGEN + fixed threshold",
                            threshold=threshold,
                            flag=fixed_flag,
                            truth=truth,
                            epsilon=epsilon,
                            t_value=args.T,
                            seed=seed,
                            corruption=corruption,
                            triaged=triaged,
                            reported_count=len(triaged),
                            re_invocations=0,
                            runtime_stage1=stage1_runtime,
                            runtime_dp_gwas=dp_gwas_runtime,
                            runtime_stage2=stage2_runtime,
                            runtime_stage3=0.0,
                            runtime_total=stage1_runtime + dp_gwas_runtime + stage2_runtime,
                            snp_retention=retention_rate,
                            re_all_count=re_all_count,
                            note="Static, epsilon-independent threshold on relative chi-square drift.",
                        )
                    )

                rows.append(
                    _row(
                        method="Stage-2-only",
                        threshold=None,
                        flag=triaged["direct_flag"],
                        truth=truth,
                        epsilon=epsilon,
                        t_value=args.T,
                        seed=seed,
                        corruption=corruption,
                        triaged=triaged,
                        reported_count=len(triaged),
                        re_invocations=0,
                        runtime_stage1=stage1_runtime,
                        runtime_dp_gwas=dp_gwas_runtime,
                        runtime_stage2=stage2_runtime,
                        runtime_stage3=0.0,
                        runtime_total=stage1_runtime + dp_gwas_runtime + stage2_runtime,
                        snp_retention=retention_rate,
                        re_all_count=re_all_count,
                        note="Stage 2 direct consistency checks only; Grey SNPs are unresolved, not counted as flags.",
                    )
                )

                re_all_start = time.perf_counter()
                re_all = _stage3_exact_or_proxy(triaged, args.maf_threshold, args.re_mode)
                re_all_runtime = time.perf_counter() - re_all_start
                re_all_flag = triaged["direct_flag"].to_numpy(dtype=bool) | re_all["stage3_flag"].to_numpy(dtype=bool)
                rows.append(
                    _row(
                        method="Proxy-RE-all",
                        threshold=None,
                        flag=re_all_flag,
                        truth=truth,
                        epsilon=epsilon,
                        t_value=args.T,
                        seed=seed,
                        corruption=corruption,
                        triaged=triaged,
                        reported_count=len(triaged),
                        re_invocations=re_all_count,
                        runtime_stage1=stage1_runtime,
                        runtime_dp_gwas=dp_gwas_runtime,
                        runtime_stage2=stage2_runtime,
                        runtime_stage3=re_all_runtime,
                        runtime_total=stage1_runtime + dp_gwas_runtime + stage2_runtime + re_all_runtime,
                        snp_retention=retention_rate,
                        re_all_count=re_all_count,
                        note="Direct checks plus proxy RE applied to every reported SNP R.",
                    )
                )

                full_start = time.perf_counter()
                grey_for_re = grey.head(args.T).copy()
                full_re = _stage3_exact_or_proxy(grey_for_re, args.maf_threshold, args.re_mode)
                full_re_runtime = time.perf_counter() - full_start
                full_flag = triaged["direct_flag"].copy()
                if len(full_re):
                    full_flag.loc[full_re.index] = full_flag.loc[full_re.index].to_numpy(dtype=bool) | full_re["stage3_flag"].to_numpy(dtype=bool)
                rows.append(
                    _row(
                        method="Full STRE",
                        threshold=None,
                        flag=full_flag,
                        truth=truth,
                        epsilon=epsilon,
                        t_value=args.T,
                        seed=seed,
                        corruption=corruption,
                        triaged=triaged,
                        reported_count=len(triaged),
                        re_invocations=len(grey_for_re),
                        runtime_stage1=stage1_runtime,
                        runtime_dp_gwas=dp_gwas_runtime,
                        runtime_stage2=stage2_runtime,
                        runtime_stage3=full_re_runtime,
                        runtime_total=stage1_runtime + dp_gwas_runtime + stage2_runtime + full_re_runtime,
                        snp_retention=retention_rate,
                        re_all_count=re_all_count,
                        note=f"Stage 1 plus Stage 2 triage plus proxy RE on top {args.T} Grey SNPs.",
                    )
                )

    raw = pd.DataFrame(rows)
    raw_path = metrics_dir / "ablation_results_raw.csv"
    agg_path = metrics_dir / "ablation_results.csv"
    raw.to_csv(raw_path, index=False)
    aggregate(raw).to_csv(agg_path, index=False)
    print(f"Baseline GWAS runtime seconds: {baseline_runtime:.4f}")
    print(f"Wrote {raw_path}")
    print(f"Wrote {agg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
