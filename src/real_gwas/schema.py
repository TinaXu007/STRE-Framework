"""Column schema and aliases for public GWAS summary statistics."""

from __future__ import annotations

import re
from typing import Dict, Iterable, Optional

STANDARD_COLUMNS = [
    "rsid",
    "chr",
    "pos",
    "effect_allele",
    "other_allele",
    "beta_or_or",
    "se",
    "p",
    "maf",
    "eaf",
    "n",
    "n_cases",
    "n_controls",
]

DERIVED_COLUMNS = [
    "z",
    "chi_square",
    "chi_square_from_p",
    "chi_square_from_beta_se",
    "effect_type",
]

NUMERIC_COLUMNS = [
    "pos",
    "beta_or_or",
    "se",
    "p",
    "maf",
    "eaf",
    "n",
    "n_cases",
    "n_controls",
    "z",
    "chi_square",
]

COLUMN_ALIASES: Dict[str, Iterable[str]] = {
    "rsid": [
        "rsid",
        "hm_rsid",
        "snp",
        "snpid",
        "snp_id",
        "variant_id",
        "marker_id",
        "dbsnp",
        "id",
    ],
    "variant": ["variant", "markername", "marker_name", "locus"],
    "chr": [
        "chr",
        "chrom",
        "chromosome",
        "chromosome_name",
        "hm_chromosome",
        "#chrom",
    ],
    "pos": [
        "pos",
        "position",
        "bp",
        "base_pair_location",
        "hm_base_pair_location",
        "genpos",
        "basepair",
    ],
    "effect_allele": [
        "effect_allele",
        "hm_effect_allele",
        "ea",
        "a1",
        "allele1",
        "tested_allele",
        "effectallele",
        "minor_allele",
        "alt",
    ],
    "other_allele": [
        "other_allele",
        "hm_other_allele",
        "non_effect_allele",
        "noneffect_allele",
        "nea",
        "oa",
        "a2",
        "allele0",
        "ref",
    ],
    "ref_allele": ["ref", "reference_allele", "reference"],
    "alt_allele": ["alt", "alternate_allele", "alternative_allele"],
    "beta_or_or": [
        "beta",
        "effect",
        "estimate",
        "log_odds",
        "log_or",
        "odds_ratio",
        "or",
        "beta_or_or",
    ],
    "se": [
        "se",
        "standard_error",
        "stderr",
        "std_error",
        "sebeta",
        "beta_se",
    ],
    "p": [
        "p",
        "pval",
        "p_value",
        "pvalue",
        "p_value_reported",
        "p.value",
    ],
    "neg_log10_p": ["neg_log10_p", "minus_log10_p", "log10p", "mlogp"],
    "maf": [
        "maf",
        "minor_af",
        "minoraf",
        "minor_allele_frequency",
        "minor_allele_freq",
    ],
    "eaf": [
        "eaf",
        "effect_allele_frequency",
        "hm_effect_allele_frequency",
        "freq",
        "frq",
        "a1freq",
        "a1_freq",
        "allele_frequency",
        "af",
    ],
    "n": [
        "n",
        "n_total",
        "total_n",
        "samplesize",
        "sample_size",
        "n_samples",
        "n_complete_samples",
    ],
    "n_cases": ["n_cases", "ncase", "n_case", "cases", "casen", "n_cases_total"],
    "n_controls": [
        "n_controls",
        "ncontrol",
        "n_control",
        "controls",
        "controln",
        "n_controls_total",
    ],
    "z": ["z", "zscore", "z_score", "tstat", "t_stat", "stat"],
    "chi_square": ["chi2", "chisq", "chi_square", "chi_squared"],
    "info": ["info", "imputation_info", "impute_info"],
}

OR_SOURCE_COLUMNS = {"odds_ratio", "or"}
BETA_SOURCE_COLUMNS = {"beta", "effect", "estimate", "log_odds", "log_or"}

_NORMALIZE_RE = re.compile(r"[^a-z0-9#]+")


def normalize_column_name(name: object) -> str:
    """Normalize a raw column name for case-insensitive alias matching."""
    return _NORMALIZE_RE.sub("_", str(name).strip().lower()).strip("_")


def first_present(columns: Iterable[str], aliases: Iterable[str]) -> Optional[str]:
    """Return the first raw column whose normalized name matches an alias."""
    normalized = {normalize_column_name(col): col for col in columns}
    for alias in aliases:
        hit = normalized.get(normalize_column_name(alias))
        if hit is not None:
            return hit
    return None
