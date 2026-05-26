"""Exports for external summary-statistics QC tools."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


def _series_or_na(df: pd.DataFrame, column: str):
    if column in df.columns:
        return df[column]
    return pd.NA


def to_mungesumstats(df: pd.DataFrame) -> pd.DataFrame:
    """Return a MungeSumstats-friendly column layout."""
    return pd.DataFrame(
        {
            "SNP": _series_or_na(df, "rsid"),
            "CHR": _series_or_na(df, "chr"),
            "BP": _series_or_na(df, "pos"),
            "A1": _series_or_na(df, "effect_allele"),
            "A2": _series_or_na(df, "other_allele"),
            "BETA": _series_or_na(df, "beta_or_or"),
            "SE": _series_or_na(df, "se"),
            "P": _series_or_na(df, "p"),
            "FRQ": _series_or_na(df, "eaf"),
            "N": _series_or_na(df, "n"),
        }
    )


def to_checksummstats(df: pd.DataFrame) -> pd.DataFrame:
    """Return a CheckSumStats-style harmonized summary-stat table."""
    return pd.DataFrame(
        {
            "SNPID": _series_or_na(df, "rsid"),
            "CHR": _series_or_na(df, "chr"),
            "POS": _series_or_na(df, "pos"),
            "EffectAllele": _series_or_na(df, "effect_allele"),
            "OtherAllele": _series_or_na(df, "other_allele"),
            "BETA": _series_or_na(df, "beta_or_or"),
            "SE": _series_or_na(df, "se"),
            "P": _series_or_na(df, "p"),
            "EAF": _series_or_na(df, "eaf"),
            "N": _series_or_na(df, "n"),
        }
    )


def to_dentist(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DENTIST-friendly summary-stat table."""
    return pd.DataFrame(
        {
            "SNP": _series_or_na(df, "rsid"),
            "CHR": _series_or_na(df, "chr"),
            "BP": _series_or_na(df, "pos"),
            "A1": _series_or_na(df, "effect_allele"),
            "A2": _series_or_na(df, "other_allele"),
            "freq": _series_or_na(df, "eaf"),
            "b": _series_or_na(df, "beta_or_or"),
            "se": _series_or_na(df, "se"),
            "p": _series_or_na(df, "p"),
            "N": _series_or_na(df, "n"),
        }
    )


def export_qc_formats(df: pd.DataFrame, output_dir: str | Path, prefix: str) -> Dict[str, Path]:
    """Write MungeSumstats, CheckSumStats, and DENTIST TSV files."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "mungesumstats": output / f"{prefix}.mungesumstats.tsv.gz",
        "checksummstats": output / f"{prefix}.checksummstats.tsv.gz",
        "dentist": output / f"{prefix}.dentist.tsv.gz",
    }
    to_mungesumstats(df).to_csv(paths["mungesumstats"], sep="\t", index=False, compression="gzip")
    to_checksummstats(df).to_csv(paths["checksummstats"], sep="\t", index=False, compression="gzip")
    to_dentist(df).to_csv(paths["dentist"], sep="\t", index=False, compression="gzip")
    return paths
