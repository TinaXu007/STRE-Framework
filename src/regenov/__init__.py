"""
REGenOV: Reverse Engineering based GWAS Outcome Validation

This module implements the REGenOV algorithm for validating reported GWAS
statistics by reverse engineering case genotype counts and comparing MAFs.
"""

from .reverse_engineering import (
    find_target_region_and_search,
    get_best_guess,
    validate_single_snp
)

from .grid_search import (
    grid_search_rectangle,
    recursive_search,
    mc_find_outer_points
)

__all__ = [
    'find_target_region_and_search',
    'get_best_guess',
    'validate_single_snp',
    'grid_search_rectangle',
    'recursive_search',
    'mc_find_outer_points'
]
