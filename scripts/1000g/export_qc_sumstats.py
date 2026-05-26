#!/usr/bin/env python3
"""Export 1000G STRE summary statistics for external QC tools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


CONDITIONS = {
    "clean": "reported_clean_eps1.0_seed11.tsv.gz",
    "chisq_shift": "reported_uniform_chi_square_shift_eps1.0_seed11.tsv.gz",
    "allele_flip": "reported_allele_flip_eps1.0_seed11.tsv.gz",
    "maf_stat_mismatch": "reported_maf_stat_mismatch_eps1.0_seed11.tsv.gz",
    "row_swap": "reported_row_swap_eps1.0_seed11.tsv.gz",
    "statistic_perturbation": "reported_stat_perturbation_eps1.0_seed11.tsv.gz",
}


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Return a conservative summary-stat table with common QC-tool columns."""
    out = pd.DataFrame(
        {
            "SNP": df["rsid"],
            "CHR": df["chr"],
            "BP": df["pos"],
            "A1": df["effect_allele"],
            "A2": df["other_allele"],
            "BETA": df["beta"],
            "SE": df["se"],
            "Z": df["beta"] / df["se"],
            "P": df["p"],
            "CHISQ": df["chi_square"],
            "EAF": df["eaf"],
            "MAF": df["maf"],
            "N": df["n_case"] + df["n_control"],
            "N_CASE": df["n_case"],
            "N_CONTROL": df["n_control"],
            "OR": df["odds_ratio"],
        }
    )
    out["CHR"] = out["CHR"].astype(str).str.replace("chr", "", regex=False)
    out["P"] = out["P"].clip(lower=np.nextafter(0, 1), upper=1.0)
    return out


def reference_af(variants_path: Path) -> pd.DataFrame:
    variants = pd.read_csv(variants_path, sep="\t")
    return pd.DataFrame(
        {
            "SNP": variants["rsid"],
            "CHR": variants["chr"],
            "BP": variants["pos"],
            "A1": variants["effect_allele"],
            "A2": variants["other_allele"],
            "AF": variants["eaf"],
            "EAF": variants["eaf"],
            "MAF": variants["maf"],
        }
    )


def truth_table(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    if "is_corrupted" not in df.columns:
        is_corrupted = pd.Series(False, index=df.index)
        corruption_type = pd.Series("clean", index=df.index)
    else:
        is_corrupted = df["is_corrupted"].astype(bool)
        corruption_type = df["corruption_type"]
    return pd.DataFrame(
        {
            "condition": condition,
            "variant_index": df["variant_index"],
            "SNP": df["rsid"],
            "CHR": df["chr"],
            "BP": df["pos"],
            "is_corrupted": is_corrupted,
            "corruption_type": corruption_type,
        }
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--medium-output", default="outputs/1000g_stre_medium")
    p.add_argument("--variants", default="data/1000g/processed/1000g_chr22_2504ind_50000snp_seed42.variants.tsv")
    p.add_argument("--qc-output", default="outputs/1000g_stre_medium/qc_comparison")
    return p


def main() -> int:
    args = parser().parse_args()
    medium = Path(args.medium_output)
    qc = Path(args.qc_output)
    exports = qc / "exports"
    dentist_exports = exports / "dentist_cojo"
    truth_dir = qc / "ground_truth"
    logs = qc / "logs"
    exports.mkdir(parents=True, exist_ok=True)
    dentist_exports.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    manifest = []
    for condition, filename in CONDITIONS.items():
        source = medium / "summaries" / filename
        if not source.exists():
            raise FileNotFoundError(source)
        df = pd.read_csv(source, sep="\t")
        exported = exports / f"{condition}.sumstats.tsv.gz"
        dentist_exported = dentist_exports / f"{condition}.dentist_cojo.tsv.gz"
        truth_path = truth_dir / f"{condition}.ground_truth.tsv"
        standardized = standardize(df)
        standardized.to_csv(exported, sep="\t", index=False, compression="gzip")
        standardized.rename(
            columns={"EAF": "freq", "BETA": "beta", "P": "p"}
        )[["SNP", "A1", "A2", "freq", "beta", "SE", "p", "N"]].rename(columns={"SE": "se"}).to_csv(
            dentist_exported, sep="\t", index=False, compression="gzip"
        )
        truth_table(df, condition).to_csv(truth_path, sep="\t", index=False)
        manifest.append(
            {
                "condition": condition,
                "source": str(source),
                "export": str(exported),
                "dentist_cojo_export": str(dentist_exported),
                "ground_truth": str(truth_path),
                "n_snps": int(len(df)),
                "n_corrupted": int(df["is_corrupted"].sum()) if "is_corrupted" in df.columns else 0,
            }
        )

    ref = reference_af(Path(args.variants))
    ref_path = exports / "reference_af.tsv.gz"
    ref.to_csv(ref_path, sep="\t", index=False, compression="gzip")
    (exports / "manifest.json").write_text(json.dumps({"files": manifest, "reference_af": str(ref_path)}, indent=2), encoding="utf-8")
    print(f"Wrote QC exports to {exports}")
    print(f"Wrote ground truth to {truth_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
