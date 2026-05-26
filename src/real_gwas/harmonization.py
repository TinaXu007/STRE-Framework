"""Allele harmonization and derived statistic calculations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Dict, Optional

import numpy as np
import pandas as pd

VALID_BASES = {"A", "C", "G", "T"}
AMBIGUOUS_PAIRS = {frozenset(("A", "T")), frozenset(("C", "G"))}
COMPLEMENT = str.maketrans("ACGT", "TGCA")


@dataclass
class HarmonizationResult:
    """Harmonized summary stats plus filtering/report metadata."""

    data: pd.DataFrame
    report: Dict[str, int | float | str]


def complement_allele(allele: object) -> object:
    if pd.isna(allele):
        return pd.NA
    return str(allele).upper().translate(COMPLEMENT)


def is_biallelic_snp(effect: object, other: object) -> bool:
    if pd.isna(effect) or pd.isna(other):
        return False
    effect = str(effect).upper()
    other = str(other).upper()
    return len(effect) == 1 and len(other) == 1 and effect in VALID_BASES and other in VALID_BASES and effect != other


def is_ambiguous_pair(effect: object, other: object) -> bool:
    if not is_biallelic_snp(effect, other):
        return False
    return frozenset((str(effect).upper(), str(other).upper())) in AMBIGUOUS_PAIRS


_STD_NORMAL = NormalDist()


def chi_square_from_p_values(p_values: pd.Series) -> pd.Series:
    """Convert two-sided 1-df p-values to chi-square statistics."""
    p = pd.to_numeric(p_values, errors="coerce")
    min_positive = np.nextafter(0, 1)
    p = p.clip(lower=min_positive, upper=1.0)
    values = []
    for item in p:
        if pd.isna(item):
            values.append(np.nan)
        else:
            q = 1.0 - float(item) / 2.0
            q = min(float(np.nextafter(1.0, 0.0)), max(float(np.nextafter(0.0, 1.0)), q))
            z = _STD_NORMAL.inv_cdf(q)
            values.append(z * z)
    return pd.Series(values, index=p_values.index)


def p_values_from_chi_square(chi_square_values: pd.Series) -> pd.Series:
    """Convert 1-df chi-square statistics to two-sided p-values."""
    chi_values = pd.to_numeric(chi_square_values, errors="coerce")
    values = []
    for item in chi_values:
        if pd.isna(item) or item < 0:
            values.append(np.nan)
        else:
            values.append(math.erfc(math.sqrt(float(item) / 2.0)))
    return pd.Series(values, index=chi_square_values.index)


def compute_derived_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Fill MAF/EAF, z scores, chi-square, and p-values when possible."""
    out = df.copy()

    if "eaf" in out.columns:
        eaf = pd.to_numeric(out["eaf"], errors="coerce")
        if "maf" not in out.columns:
            out["maf"] = np.minimum(eaf, 1 - eaf)
        else:
            out["maf"] = pd.to_numeric(out["maf"], errors="coerce").fillna(np.minimum(eaf, 1 - eaf))

    if {"beta_or_or", "se"}.issubset(out.columns):
        effect = pd.to_numeric(out["beta_or_or"], errors="coerce")
        se = pd.to_numeric(out["se"], errors="coerce")
        is_or = out.get("effect_type", pd.Series("beta", index=out.index)).astype("string").str.lower() == "or"
        signed_effect = effect.copy()
        signed_effect.loc[is_or] = np.log(effect.loc[is_or].where(effect.loc[is_or] > 0))
        z = signed_effect / se.replace(0, np.nan)
        out["z_from_beta_se"] = z
        out["chi_square_from_beta_se"] = np.square(z)

    if "z" in out.columns:
        out["chi_square_from_z"] = np.square(pd.to_numeric(out["z"], errors="coerce"))

    if "p" in out.columns:
        out["p_was_zero"] = pd.to_numeric(out["p"], errors="coerce").fillna(1) <= 0
        out["chi_square_from_p"] = chi_square_from_p_values(out["p"])

    if "chi_square" not in out.columns:
        if "chi_square_from_beta_se" in out.columns:
            out["chi_square"] = out["chi_square_from_beta_se"]
            out["chi_square_source"] = "beta_se"
        elif "chi_square_from_z" in out.columns:
            out["chi_square"] = out["chi_square_from_z"]
            out["chi_square_source"] = "z"
        elif "chi_square_from_p" in out.columns:
            out["chi_square"] = out["chi_square_from_p"]
            out["chi_square_source"] = "p"
    else:
        out["chi_square"] = pd.to_numeric(out["chi_square"], errors="coerce")
        out["chi_square_source"] = "reported"

    if "p" not in out.columns and "chi_square" in out.columns:
        out["p"] = p_values_from_chi_square(out["chi_square"])

    return out


def _merge_reference(df: pd.DataFrame, reference_af: Optional[pd.DataFrame]) -> pd.DataFrame:
    if reference_af is None or reference_af.empty:
        return df.copy()

    ref = reference_af.copy()
    if "ref_eaf" not in ref.columns and "eaf" in ref.columns:
        ref = ref.rename(columns={"eaf": "ref_eaf"})
    if "ref_maf" not in ref.columns and "maf" in ref.columns:
        ref = ref.rename(columns={"maf": "ref_maf"})
    if "ref_effect_allele" not in ref.columns and "effect_allele" in ref.columns:
        ref = ref.rename(columns={"effect_allele": "ref_effect_allele"})
    if "ref_other_allele" not in ref.columns and "other_allele" in ref.columns:
        ref = ref.rename(columns={"other_allele": "ref_other_allele"})

    merge_cols = []
    if "rsid" in df.columns and "rsid" in ref.columns and df["rsid"].notna().any():
        merge_cols = ["rsid"]
    elif {"chr", "pos"}.issubset(df.columns) and {"chr", "pos"}.issubset(ref.columns):
        merge_cols = ["chr", "pos"]

    if not merge_cols:
        return df.copy()

    keep_cols = merge_cols + [
        c
        for c in ["ref_effect_allele", "ref_other_allele", "ref_eaf", "ref_maf"]
        if c in ref.columns
    ]
    ref = ref[keep_cols].drop_duplicates(subset=merge_cols)
    merged = df.merge(ref, on=merge_cols, how="left", validate="many_to_one")
    return merged


def _assign_reference_orientation(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["reference_match"] = "not_available"
    out["matched_ref_eaf"] = out.get("ref_eaf", pd.Series(np.nan, index=out.index))

    needed = {"effect_allele", "other_allele", "ref_effect_allele", "ref_other_allele", "ref_eaf"}
    if not needed.issubset(out.columns):
        return out

    ea = out["effect_allele"].astype("string")
    oa = out["other_allele"].astype("string")
    rea = out["ref_effect_allele"].astype("string")
    roa = out["ref_other_allele"].astype("string")
    ref_eaf = pd.to_numeric(out["ref_eaf"], errors="coerce")

    as_is = (ea == rea) & (oa == roa)
    swapped = (ea == roa) & (oa == rea)
    strand = (ea.map(complement_allele) == rea) & (oa.map(complement_allele) == roa)
    strand_swapped = (ea.map(complement_allele) == roa) & (oa.map(complement_allele) == rea)

    out.loc[as_is, "reference_match"] = "as_is"
    out.loc[as_is, "matched_ref_eaf"] = ref_eaf.loc[as_is]
    out.loc[swapped, "reference_match"] = "swapped"
    out.loc[swapped, "matched_ref_eaf"] = 1 - ref_eaf.loc[swapped]
    out.loc[strand, "reference_match"] = "strand_flip"
    out.loc[strand, "matched_ref_eaf"] = ref_eaf.loc[strand]
    out.loc[strand_swapped, "reference_match"] = "strand_flip_swapped"
    out.loc[strand_swapped, "matched_ref_eaf"] = 1 - ref_eaf.loc[strand_swapped]

    has_ref = ref_eaf.notna()
    unmatched = has_ref & (out["reference_match"] == "not_available")
    out.loc[unmatched, "reference_match"] = "allele_mismatch"
    return out


def _resolve_ambiguous_by_frequency(
    df: pd.DataFrame,
    freq_tolerance: float,
    ambiguous_freq_margin: float,
) -> pd.Series:
    eaf = pd.to_numeric(df.get("eaf", pd.Series(np.nan, index=df.index)), errors="coerce")
    ref = pd.to_numeric(df.get("matched_ref_eaf", pd.Series(np.nan, index=df.index)), errors="coerce")
    near_ref = (eaf - ref).abs() <= freq_tolerance
    near_flipped_ref = (eaf - (1 - ref)).abs() <= freq_tolerance
    far_from_half = (eaf - 0.5).abs() >= ambiguous_freq_margin
    ref_far_from_half = (ref - 0.5).abs() >= ambiguous_freq_margin
    return (near_ref | near_flipped_ref) & far_from_half & ref_far_from_half


def harmonize_sumstats(
    df: pd.DataFrame,
    reference_af: Optional[pd.DataFrame] = None,
    freq_tolerance: float = 0.15,
    ambiguous_freq_margin: float = 0.08,
    min_maf: float = 0.0,
    remove_unresolved_ambiguous: bool = True,
) -> HarmonizationResult:
    """
    Filter biallelic SNPs, resolve allele orientation, and derive chi-square.

    Ambiguous A/T and C/G SNPs are removed unless reference allele frequency is
    available and sufficiently far from 0.5 to resolve orientation.
    """
    started = len(df)
    out = compute_derived_statistics(df)

    for col in ["effect_allele", "other_allele"]:
        if col in out.columns:
            out[col] = out[col].astype("string").str.upper().str.strip()

    biallelic = out.apply(lambda r: is_biallelic_snp(r.get("effect_allele"), r.get("other_allele")), axis=1)
    out = out.loc[biallelic].copy()
    removed_non_biallelic = int(started - len(out))

    out = _merge_reference(out, reference_af)
    out = _assign_reference_orientation(out)

    out["is_ambiguous"] = out.apply(
        lambda r: is_ambiguous_pair(r.get("effect_allele"), r.get("other_allele")),
        axis=1,
    )
    ambiguous_resolved = _resolve_ambiguous_by_frequency(out, freq_tolerance, ambiguous_freq_margin)
    out["ambiguous_resolved_by_frequency"] = out["is_ambiguous"] & ambiguous_resolved

    removed_ambiguous = 0
    if remove_unresolved_ambiguous:
        keep = (~out["is_ambiguous"]) | out["ambiguous_resolved_by_frequency"]
        removed_ambiguous = int((~keep).sum())
        out = out.loc[keep].copy()

    if "maf" in out.columns and min_maf > 0:
        before_maf = len(out)
        out = out.loc[pd.to_numeric(out["maf"], errors="coerce") >= min_maf].copy()
        removed_low_maf = int(before_maf - len(out))
    else:
        removed_low_maf = 0

    out["frequency_delta"] = np.nan
    if {"eaf", "matched_ref_eaf"}.issubset(out.columns):
        eaf = pd.to_numeric(out["eaf"], errors="coerce")
        ref = pd.to_numeric(out["matched_ref_eaf"], errors="coerce")
        out["frequency_delta"] = np.minimum((eaf - ref).abs(), (1 - eaf - ref).abs())

    report = {
        "input_rows": int(started),
        "output_rows": int(len(out)),
        "removed_non_biallelic": removed_non_biallelic,
        "removed_unresolved_ambiguous": removed_ambiguous,
        "removed_low_maf": removed_low_maf,
        "reference_matches": int((out.get("reference_match") != "not_available").sum())
        if "reference_match" in out.columns
        else 0,
    }
    return HarmonizationResult(data=out.reset_index(drop=True), report=report)


def estimate_hwe_counts(allele_frequency: float, n_samples: int) -> list[int]:
    """Estimate genotype counts [AA, Aa, aa] under HWE for a given allele."""
    if pd.isna(allele_frequency) or pd.isna(n_samples) or n_samples <= 0:
        return [0, 0, 0]
    p = float(np.clip(allele_frequency, 0.0, 1.0))
    q = 1.0 - p
    probs = np.array([q * q, 2 * p * q, p * p], dtype=float)
    counts = np.floor(probs * int(n_samples)).astype(int)
    remainder = int(n_samples) - int(counts.sum())
    if remainder:
        counts[np.argmax(probs * int(n_samples) - counts)] += remainder
    return counts.astype(int).tolist()
