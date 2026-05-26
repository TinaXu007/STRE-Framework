"""Large-file ingestion and column standardization for GWAS summary stats."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np
import pandas as pd

from .schema import (
    BETA_SOURCE_COLUMNS,
    COLUMN_ALIASES,
    NUMERIC_COLUMNS,
    OR_SOURCE_COLUMNS,
    first_present,
    normalize_column_name,
)

VARIANT_RE = re.compile(
    r"^(?:chr)?(?P<chr>[0-9]+|X|Y|XY|MT|M)[:_](?P<pos>[0-9]+)"
    r"(?:[:_](?P<a0>[ACGT]+)[:_/](?P<a1>[ACGT]+))?$",
    re.IGNORECASE,
)


def _guess_separator(path: str | Path) -> str:
    name = str(path).lower()
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        return ","
    return "\t"


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _upper_alleles(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["effect_allele", "other_allele", "ref_allele", "alt_allele"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.upper().str.strip()
            df.loc[df[col].isin(["", "NA", "NAN", "<NA>"]), col] = pd.NA
    return df


def _copy_first_alias(raw: pd.DataFrame, out: pd.DataFrame) -> Dict[str, str]:
    source_columns: Dict[str, str] = {}
    for standard, aliases in COLUMN_ALIASES.items():
        source = first_present(raw.columns, aliases)
        if source is not None and standard not in out:
            out[standard] = raw[source]
            source_columns[standard] = source
    return source_columns


def _parse_variant_fields(df: pd.DataFrame) -> pd.DataFrame:
    if "variant" not in df.columns:
        return df

    parsed = df["variant"].astype("string").str.extract(VARIANT_RE)
    if "chr" not in df.columns:
        df["chr"] = parsed["chr"]
    else:
        df["chr"] = df["chr"].fillna(parsed["chr"])

    if "pos" not in df.columns:
        df["pos"] = parsed["pos"]
    else:
        df["pos"] = df["pos"].fillna(parsed["pos"])

    # Variant strings are often chr:pos:ref:alt. If a provider-specific effect
    # allele exists, keep it; otherwise use ALT as the effect allele.
    if "ref_allele" not in df.columns:
        df["ref_allele"] = parsed["a0"]
    else:
        df["ref_allele"] = df["ref_allele"].fillna(parsed["a0"])
    if "alt_allele" not in df.columns:
        df["alt_allele"] = parsed["a1"]
    else:
        df["alt_allele"] = df["alt_allele"].fillna(parsed["a1"])

    if "effect_allele" not in df.columns:
        df["effect_allele"] = df["alt_allele"]
    else:
        df["effect_allele"] = df["effect_allele"].fillna(df["alt_allele"])

    if "other_allele" not in df.columns:
        df["other_allele"] = np.where(
            df["effect_allele"].astype("string") == df["ref_allele"].astype("string"),
            df["alt_allele"],
            df["ref_allele"],
        )
    else:
        inferred_other = np.where(
            df["effect_allele"].astype("string") == df["ref_allele"].astype("string"),
            df["alt_allele"],
            df["ref_allele"],
        )
        df["other_allele"] = df["other_allele"].fillna(pd.Series(inferred_other, index=df.index))

    if "rsid" not in df.columns:
        df["rsid"] = df["variant"]
    else:
        df["rsid"] = df["rsid"].fillna(df["variant"])

    return df


def standardize_sumstats(df: pd.DataFrame, provider: str = "auto") -> pd.DataFrame:
    """
    Convert common GWAS Catalog, OpenGWAS, and Neale Lab columns to STRE names.

    The returned DataFrame always keeps a `source_index` column so clean and
    corrupted files can be compared after filtering or sampling.
    """
    del provider  # Alias matching is intentionally provider-tolerant.
    raw = df.copy()
    out = pd.DataFrame(index=raw.index)
    source_columns = _copy_first_alias(raw, out)

    if "neg_log10_p" in out.columns and "p" not in out.columns:
        out["p"] = np.power(10.0, -pd.to_numeric(out["neg_log10_p"], errors="coerce"))

    out = _parse_variant_fields(out)
    out = _upper_alleles(out)
    out = _coerce_numeric(out)

    if "maf" not in out.columns and "eaf" in out.columns:
        eaf = pd.to_numeric(out["eaf"], errors="coerce")
        out["maf"] = np.minimum(eaf, 1 - eaf)
    if "eaf" not in out.columns and "maf" in out.columns:
        out["eaf"] = pd.to_numeric(out["maf"], errors="coerce")

    if "n" not in out.columns and {"n_cases", "n_controls"}.issubset(out.columns):
        out["n"] = out["n_cases"] + out["n_controls"]

    effect_source = normalize_column_name(source_columns.get("beta_or_or", ""))
    if effect_source in OR_SOURCE_COLUMNS:
        out["effect_type"] = "or"
    elif effect_source in BETA_SOURCE_COLUMNS:
        out["effect_type"] = "beta"
    elif "beta_or_or" in out.columns:
        out["effect_type"] = "beta"

    if "source_index" not in out.columns:
        out.insert(0, "source_index", np.arange(len(out), dtype=np.int64))

    out.attrs["source_columns"] = source_columns
    return out


def iter_sumstats(
    path: str | Path,
    provider: str = "auto",
    chunksize: int = 1_000_000,
    max_rows: Optional[int] = None,
) -> Iterator[pd.DataFrame]:
    """Yield standardized chunks from a plain or gzipped GWAS TSV/CSV file."""
    sep = _guess_separator(path)
    read_rows = 0
    reader = pd.read_csv(
        path,
        sep=sep,
        compression="infer",
        chunksize=chunksize,
        low_memory=False,
    )
    for chunk in reader:
        if max_rows is not None:
            remaining = max_rows - read_rows
            if remaining <= 0:
                break
            chunk = chunk.iloc[:remaining].copy()
        standardized = standardize_sumstats(chunk, provider=provider)
        standardized["source_index"] = standardized["source_index"] + read_rows
        read_rows += len(standardized)
        yield standardized


def read_sumstats(
    path: str | Path,
    provider: str = "auto",
    chunksize: int = 1_000_000,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Read a GWAS summary-statistics file into a standardized DataFrame."""
    chunks = list(iter_sumstats(path, provider=provider, chunksize=chunksize, max_rows=max_rows))
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def read_reference_af(
    path: str | Path,
    provider: str = "auto",
    chunksize: int = 1_000_000,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Read 1000 Genomes, gnomAD, or custom reference allele-frequency tables.

    The input may use the same aliases as summary stats. Reference columns are
    renamed with `ref_` prefixes where needed by harmonization.
    """
    ref = read_sumstats(path, provider=provider, chunksize=chunksize, max_rows=max_rows)
    rename = {
        "effect_allele": "ref_effect_allele",
        "other_allele": "ref_other_allele",
        "eaf": "ref_eaf",
        "maf": "ref_maf",
    }
    return ref.rename(columns={k: v for k, v in rename.items() if k in ref.columns})
