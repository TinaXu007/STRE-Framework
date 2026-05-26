"""Real-data corruption operators for summary-statistics experiments."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .harmonization import chi_square_from_p_values, complement_allele, p_values_from_chi_square

STAT_COLUMNS = [
    "beta_or_or",
    "se",
    "p",
    "z",
    "chi_square",
    "chi_square_from_p",
    "chi_square_from_beta_se",
]

FREQ_COLUMNS = ["maf", "eaf"]


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def _select_indices(df: pd.DataFrame, fraction: float, seed: Optional[int]) -> np.ndarray:
    if len(df) == 0:
        return np.array([], dtype=int)
    fraction = float(np.clip(fraction, 0.0, 1.0))
    n = max(1, int(round(len(df) * fraction))) if fraction > 0 else 0
    if n == 0:
        return np.array([], dtype=int)
    return _rng(seed).choice(df.index.to_numpy(), size=n, replace=False)


def _mark_corrupted(df: pd.DataFrame, indices: Iterable[int], corruption_type: str) -> pd.DataFrame:
    out = df.copy()
    if "is_corrupted" not in out.columns:
        out["is_corrupted"] = False
    if "corruption_type" not in out.columns:
        out["corruption_type"] = "none"
    indices = list(indices)
    out.loc[indices, "is_corrupted"] = True
    out.loc[indices, "corruption_type"] = corruption_type
    return out


def uniform_chi_square_inflation(
    df: pd.DataFrame,
    factor: float = 1.25,
    fraction: float = 1.0,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Inflate reported chi-square statistics and recompute p-values."""
    out = _mark_corrupted(df, _select_indices(df, fraction, seed), "uniform_chi_square_inflation")
    idx = out.index[out["corruption_type"] == "uniform_chi_square_inflation"]
    if "chi_square" not in out.columns and "chi_square_from_p" in out.columns:
        out["chi_square"] = out["chi_square_from_p"]
    out.loc[idx, "chi_square"] = pd.to_numeric(out.loc[idx, "chi_square"], errors="coerce") * factor
    out.loc[idx, "p"] = p_values_from_chi_square(out.loc[idx, "chi_square"])
    out.loc[idx, "chi_square_source"] = "corrupted_inflation"
    return out


def random_snp_row_swap(
    df: pd.DataFrame,
    fraction: float = 0.05,
    seed: Optional[int] = None,
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Swap association-statistic columns between random SNP rows."""
    out = _mark_corrupted(df, _select_indices(df, fraction, seed), "random_snp_row_swap")
    idx = out.index[out["corruption_type"] == "random_snp_row_swap"].to_numpy()
    if len(idx) < 2:
        return out
    cols = [c for c in (columns or STAT_COLUMNS) if c in out.columns]
    if not cols:
        return out
    shuffled = idx.copy()
    _rng(seed).shuffle(shuffled)
    out.loc[idx, cols] = out.loc[shuffled, cols].to_numpy()
    return out


def maf_statistic_mismatch(
    df: pd.DataFrame,
    fraction: float = 0.05,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Shuffle MAF/EAF values while preserving SNP identities and statistics."""
    out = _mark_corrupted(df, _select_indices(df, fraction, seed), "maf_statistic_mismatch")
    idx = out.index[out["corruption_type"] == "maf_statistic_mismatch"].to_numpy()
    if len(idx) < 2:
        return out
    cols = [c for c in FREQ_COLUMNS if c in out.columns]
    shuffled = idx.copy()
    _rng(seed).shuffle(shuffled)
    out.loc[idx, cols] = out.loc[shuffled, cols].to_numpy()
    return out


def allele_strand_flip(
    df: pd.DataFrame,
    fraction: float = 0.05,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Introduce allele-label errors by swapping or complementing allele columns.

    The association statistics are left unchanged, which mimics a mislabeled
    effect allele or unresolved strand flip in a published summary-stat file.
    """
    out = _mark_corrupted(df, _select_indices(df, fraction, seed), "allele_strand_flip")
    idx = out.index[out["corruption_type"] == "allele_strand_flip"].to_numpy()
    if len(idx) == 0 or not {"effect_allele", "other_allele"}.issubset(out.columns):
        return out

    modes = _rng(seed).choice(["swap", "complement"], size=len(idx), replace=True)
    swap_idx = idx[modes == "swap"]
    comp_idx = idx[modes == "complement"]

    if len(swap_idx):
        old_effect = out.loc[swap_idx, "effect_allele"].copy()
        out.loc[swap_idx, "effect_allele"] = out.loc[swap_idx, "other_allele"].to_numpy()
        out.loc[swap_idx, "other_allele"] = old_effect.to_numpy()
        if "eaf" in out.columns:
            out.loc[swap_idx, "eaf"] = 1 - pd.to_numeric(out.loc[swap_idx, "eaf"], errors="coerce")
        if "maf" in out.columns and "eaf" in out.columns:
            eaf = pd.to_numeric(out.loc[swap_idx, "eaf"], errors="coerce")
            out.loc[swap_idx, "maf"] = np.minimum(eaf, 1 - eaf)

    if len(comp_idx):
        out.loc[comp_idx, "effect_allele"] = out.loc[comp_idx, "effect_allele"].map(complement_allele)
        out.loc[comp_idx, "other_allele"] = out.loc[comp_idx, "other_allele"].map(complement_allele)

    return out


def p_value_truncation(
    df: pd.DataFrame,
    fraction: float = 0.05,
    decimals: int = 3,
    floor: float = 1e-300,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Round or floor p-values to mimic publication/download truncation."""
    out = _mark_corrupted(df, _select_indices(df, fraction, seed), "p_value_truncation")
    idx = out.index[out["corruption_type"] == "p_value_truncation"]
    if "p" not in out.columns:
        return out
    p = pd.to_numeric(out.loc[idx, "p"], errors="coerce")
    truncated = p.round(decimals).clip(lower=floor, upper=1.0)
    very_small = p < floor
    truncated.loc[very_small] = floor
    out.loc[idx, "p"] = truncated
    out.loc[idx, "chi_square_from_p"] = chi_square_from_p_values(truncated.clip(lower=np.nextafter(0, 1)))
    out.loc[idx, "p_truncated"] = True
    return out


CORRUPTION_OPERATORS = {
    "uniform_chi_square_inflation": uniform_chi_square_inflation,
    "row_swap": random_snp_row_swap,
    "random_snp_row_swap": random_snp_row_swap,
    "maf_statistic_mismatch": maf_statistic_mismatch,
    "allele_strand_flip": allele_strand_flip,
    "p_value_truncation": p_value_truncation,
}


def apply_corruption(
    df: pd.DataFrame,
    corruption_type: str,
    fraction: float = 0.05,
    seed: Optional[int] = None,
    **kwargs,
) -> pd.DataFrame:
    """Apply one named corruption operator to a clean summary-stat DataFrame."""
    if corruption_type in {"none", "clean", ""}:
        out = df.copy()
        out["is_corrupted"] = False
        out["corruption_type"] = "none"
        return out
    try:
        operator = CORRUPTION_OPERATORS[corruption_type]
    except KeyError as exc:
        valid = ", ".join(sorted(CORRUPTION_OPERATORS))
        raise ValueError(f"Unknown corruption_type={corruption_type!r}; valid: {valid}") from exc
    return operator(df, fraction=fraction, seed=seed, **kwargs)
