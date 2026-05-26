import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from real_gwas.corruption import apply_corruption
from real_gwas.experiments import RealGWASConfig, run_real_gwas_experiment, triage_summary_stats
from real_gwas.harmonization import harmonize_sumstats
from real_gwas.ingestion import standardize_sumstats


def _toy_sumstats():
    return pd.DataFrame(
        {
            "SNP": ["rs1", "rs2", "rs3", "rs4"],
            "CHR": [1, 1, 1, 2],
            "BP": [101, 102, 103, 201],
            "A1": ["A", "C", "A", "G"],
            "A2": ["C", "T", "T", "A"],
            "BETA": [0.10, 0.20, 0.05, -0.10],
            "SE": [0.05, 0.10, 0.05, 0.05],
            "P": [0.04550026, 0.04550026, 0.3173105, 0.04550026],
            "FRQ": [0.20, 0.35, 0.49, 0.15],
            "N": [10000, 10000, 10000, 10000],
        }
    )


def _toy_reference():
    return pd.DataFrame(
        {
            "rsid": ["rs1", "rs2", "rs3", "rs4"],
            "ref_effect_allele": ["A", "C", "A", "G"],
            "ref_other_allele": ["C", "T", "T", "A"],
            "ref_eaf": [0.21, 0.34, 0.50, 0.16],
        }
    )


def test_standardize_and_harmonize_filters_unresolved_ambiguous():
    standardized = standardize_sumstats(_toy_sumstats())
    result = harmonize_sumstats(standardized, reference_af=_toy_reference())
    assert {"rsid", "chr", "pos", "effect_allele", "other_allele", "chi_square"}.issubset(result.data.columns)
    assert "rs3" not in set(result.data["rsid"])
    assert result.report["removed_unresolved_ambiguous"] == 1


def test_corruption_marks_rows_and_triage_detects_p_truncation():
    standardized = standardize_sumstats(_toy_sumstats())
    result = harmonize_sumstats(standardized, reference_af=_toy_reference())
    corrupted = apply_corruption(result.data, "p_value_truncation", fraction=0.5, seed=1, decimals=1)
    assert corrupted["is_corrupted"].sum() >= 1
    triaged = triage_summary_stats(corrupted)
    assert "final_flagged" not in triaged.columns
    assert triaged["triage_flagged"].sum() >= 1


def test_smoke_run_real_gwas_experiment(tmp_path):
    sumstats = _toy_sumstats()
    ref = pd.DataFrame(
        {
            "SNP": ["rs1", "rs2", "rs3", "rs4"],
            "A1": ["A", "C", "A", "G"],
            "A2": ["C", "T", "T", "A"],
            "FRQ": [0.21, 0.34, 0.50, 0.16],
        }
    )
    sumstats_path = tmp_path / "sumstats.tsv"
    ref_path = tmp_path / "ref.tsv"
    sumstats.to_csv(sumstats_path, sep="\t", index=False)
    ref.to_csv(ref_path, sep="\t", index=False)

    outputs = run_real_gwas_experiment(
        RealGWASConfig(
            sumstats_path=sumstats_path,
            reference_af_path=ref_path,
            output_dir=tmp_path / "out",
            subset_sizes=[2],
            grey_rates=[0.5],
            corruptions=["none", "p_value_truncation"],
            corruption_fraction=0.5,
            regenov_mode="proxy",
            make_plots=False,
        )
    )
    metrics = pd.read_csv(outputs["metrics_csv"])
    assert len(metrics) == 4
    assert np.isfinite(metrics["runtime_seconds"]).all()
