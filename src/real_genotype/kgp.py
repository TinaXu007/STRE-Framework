"""1000 Genomes Phase 3 VCF acquisition and genotype-matrix conversion."""

from __future__ import annotations

import gzip
import json
import shutil
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

KGP_RELEASE_BASE = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502"
KGP_PANEL_URL = f"{KGP_RELEASE_BASE}/integrated_call_samples_v3.20130502.ALL.panel"
KGP_CHR_URLS = {
    str(chrom): f"{KGP_RELEASE_BASE}/ALL.chr{chrom}.phase3_shapeit2_mvncall_integrated_v5a.20130502.genotypes.vcf.gz"
    for chrom in range(1, 23)
}
KGP_CHR_URLS["22"] = f"{KGP_RELEASE_BASE}/ALL.chr22.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"


@dataclass
class PreparedMatrix:
    matrix_path: Path
    variants_path: Path
    samples_path: Path
    reference_af_path: Path
    metadata_path: Path


def download_file(url: str, output_path: str | Path, overwrite: bool = False) -> Path:
    """Download a file if missing."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 0 and not overwrite:
        return output
    with urllib.request.urlopen(url) as response, open(output, "wb") as handle:
        shutil.copyfileobj(response, handle)
    return output


def download_1000g_chr22(raw_dir: str | Path, overwrite: bool = False) -> dict[str, Path]:
    """Download chr22 Phase 3 VCF and the sample panel."""
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    vcf_url = KGP_CHR_URLS["22"]
    panel_url = KGP_PANEL_URL
    return {
        "vcf": download_file(vcf_url, raw / Path(vcf_url).name, overwrite=overwrite),
        "panel": download_file(panel_url, raw / Path(panel_url).name, overwrite=overwrite),
    }


def read_panel(panel_path: str | Path) -> pd.DataFrame:
    """Read the 1000G sample panel with robust column handling."""
    panel = pd.read_csv(panel_path, sep="\t", dtype=str)
    if set(["sample", "pop", "super_pop", "gender"]).issubset(panel.columns):
        return panel
    if panel.shape[1] >= 4:
        panel = panel.iloc[:, :4].copy()
        panel.columns = ["sample", "pop", "super_pop", "gender"]
        return panel
    raise ValueError(f"Unexpected 1000G panel format: {panel_path}")


def _parse_gt(gt_field: str) -> int:
    gt = gt_field.split(":", 1)[0]
    if "." in gt:
        return -1
    sep = "|" if "|" in gt else "/"
    parts = gt.split(sep)
    if len(parts) != 2:
        return -1
    try:
        alleles = [int(part) for part in parts]
    except ValueError:
        return -1
    if any(allele not in (0, 1) for allele in alleles):
        return -1
    return int(sum(alleles))


def _choose_samples(
    vcf_samples: list[str],
    panel: pd.DataFrame,
    max_individuals: Optional[int],
    seed: int,
    superpops: Optional[Iterable[str]] = None,
) -> list[str]:
    rng = np.random.default_rng(seed)
    available = pd.DataFrame({"sample": vcf_samples}).merge(panel, on="sample", how="left")
    if superpops:
        wanted = {item.strip().upper() for item in superpops}
        available = available[available["super_pop"].str.upper().isin(wanted)].copy()
    available = available[available["sample"].isin(vcf_samples)].copy()
    if max_individuals and max_individuals < len(available):
        selected = available.sample(n=max_individuals, random_state=seed)["sample"].tolist()
    else:
        selected = available["sample"].tolist()
    rng.shuffle(selected)
    return selected


def _impute_and_recode_minor(
    matrix: np.ndarray,
    ref_alleles: list[str],
    alt_alleles: list[str],
    max_individual_missing: float,
    max_snp_missing: float,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], np.ndarray]:
    missing = matrix < 0
    individual_missing = missing.mean(axis=1) if matrix.shape[1] else np.ones(matrix.shape[0])
    keep_individuals = individual_missing <= max_individual_missing
    matrix = matrix[keep_individuals, :]
    missing = matrix < 0
    snp_missing = missing.mean(axis=0) if matrix.shape[0] else np.ones(matrix.shape[1])
    keep_snps = snp_missing <= max_snp_missing
    matrix = matrix[:, keep_snps]
    ref = [allele for allele, keep in zip(ref_alleles, keep_snps) if keep]
    alt = [allele for allele, keep in zip(alt_alleles, keep_snps) if keep]

    if matrix.size == 0:
        return matrix.astype(np.int8), keep_individuals, ref, alt, keep_snps

    for j in range(matrix.shape[1]):
        col = matrix[:, j]
        observed = col[col >= 0]
        fill = int(np.rint(observed.mean())) if len(observed) else 0
        col[col < 0] = fill
        matrix[:, j] = col

    allele_freq = matrix.sum(axis=0) / (2.0 * matrix.shape[0])
    flip = allele_freq > 0.5
    matrix[:, flip] = 2 - matrix[:, flip]
    ref_arr = np.array(ref, dtype=object)
    alt_arr = np.array(alt, dtype=object)
    minor = np.where(flip, ref_arr, alt_arr)
    other = np.where(flip, alt_arr, ref_arr)
    return matrix.astype(np.int8), keep_individuals, minor.tolist(), other.tolist(), keep_snps


def parse_vcf_to_matrix(
    vcf_path: str | Path,
    panel_path: str | Path,
    output_dir: str | Path,
    chrom: str = "22",
    max_individuals: Optional[int] = 500,
    max_snps: Optional[int] = 5_000,
    min_maf: float = 0.01,
    max_snp_missing: float = 0.02,
    max_individual_missing: float = 0.05,
    seed: int = 42,
    superpops: Optional[Iterable[str]] = None,
) -> PreparedMatrix:
    """Parse a Phase 3 VCF into a minor-allele-count matrix."""
    started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panel = read_panel(panel_path)

    selected_samples: list[str] = []
    selected_indices: list[int] = []
    variant_rows: list[dict] = []
    ref_alleles: list[str] = []
    alt_alleles: list[str] = []
    genotype_rows: list[list[int]] = []

    with gzip.open(vcf_path, "rt") as handle:
        for line in handle:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                header = line.rstrip("\n").split("\t")
                vcf_samples = header[9:]
                selected_samples = _choose_samples(vcf_samples, panel, max_individuals, seed, superpops)
                sample_to_idx = {sample: idx for idx, sample in enumerate(vcf_samples)}
                selected_indices = [sample_to_idx[sample] for sample in selected_samples]
                continue
            if not selected_indices:
                continue
            fields = line.rstrip("\n").split("\t")
            ref, alt = fields[3].upper(), fields[4].upper()
            if len(ref) != 1 or len(alt) != 1 or "," in alt:
                continue
            if ref not in {"A", "C", "G", "T"} or alt not in {"A", "C", "G", "T"}:
                continue

            sample_fields = fields[9:]
            dosages = [_parse_gt(sample_fields[idx]) for idx in selected_indices]
            arr = np.array(dosages, dtype=np.int8)
            observed = arr[arr >= 0]
            if len(observed) == 0:
                continue
            missing_rate = float((arr < 0).mean())
            if missing_rate > max_snp_missing:
                continue
            alt_freq = observed.sum() / (2.0 * len(observed))
            maf = min(alt_freq, 1.0 - alt_freq)
            if maf < min_maf:
                continue

            variant_rows.append(
                {
                    "variant_index": len(variant_rows),
                    "rsid": fields[2] if fields[2] != "." else f"{fields[0]}:{fields[1]}:{ref}:{alt}",
                    "chr": str(fields[0]).replace("chr", ""),
                    "pos": int(fields[1]),
                    "ref": ref,
                    "alt": alt,
                    "vcf_alt_eaf": alt_freq,
                    "pre_filter_missing_rate": missing_rate,
                }
            )
            ref_alleles.append(ref)
            alt_alleles.append(alt)
            genotype_rows.append(dosages)
            if max_snps and len(variant_rows) >= max_snps:
                break

    if not genotype_rows:
        raise RuntimeError(f"No biallelic SNPs parsed from {vcf_path}")

    matrix = np.array(genotype_rows, dtype=np.int8).T
    matrix, keep_individuals, minor_alleles, other_alleles, keep_snps = _impute_and_recode_minor(
        matrix,
        ref_alleles,
        alt_alleles,
        max_individual_missing=max_individual_missing,
        max_snp_missing=max_snp_missing,
    )
    variants = pd.DataFrame(variant_rows).loc[keep_snps].reset_index(drop=True)
    variants["variant_index"] = np.arange(len(variants))
    variants["effect_allele"] = minor_alleles
    variants["other_allele"] = other_alleles
    variants["eaf"] = matrix.sum(axis=0) / (2.0 * matrix.shape[0])
    variants["maf"] = np.minimum(variants["eaf"], 1 - variants["eaf"])

    sample_df = pd.DataFrame({"sample": selected_samples}).merge(panel, on="sample", how="left")
    sample_df = sample_df.loc[keep_individuals].reset_index(drop=True)
    sample_df["sample_index"] = np.arange(len(sample_df))

    prefix = f"1000g_chr{chrom}_{matrix.shape[0]}ind_{matrix.shape[1]}snp_seed{seed}"
    matrix_path = output / f"{prefix}.genotypes.npy"
    variants_path = output / f"{prefix}.variants.tsv"
    samples_path = output / f"{prefix}.samples.tsv"
    reference_af_path = output / f"{prefix}.reference_af.tsv"
    metadata_path = output / f"{prefix}.metadata.json"

    np.save(matrix_path, matrix)
    variants.to_csv(variants_path, sep="\t", index=False)
    sample_df.to_csv(samples_path, sep="\t", index=False)
    variants[
        ["rsid", "chr", "pos", "effect_allele", "other_allele", "eaf", "maf"]
    ].to_csv(reference_af_path, sep="\t", index=False)

    metadata = {
        "source_vcf": str(vcf_path),
        "source_panel": str(panel_path),
        "chrom": chrom,
        "n_individuals": int(matrix.shape[0]),
        "n_snps": int(matrix.shape[1]),
        "max_individuals": max_individuals,
        "max_snps": max_snps,
        "min_maf": min_maf,
        "max_snp_missing": max_snp_missing,
        "max_individual_missing": max_individual_missing,
        "seed": seed,
        "runtime_seconds": time.perf_counter() - started,
        "source_note": "1000 Genomes Phase 3 GRCh37 VCF; genotypes encoded as minor-allele counts.",
    }
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return PreparedMatrix(matrix_path, variants_path, samples_path, reference_af_path, metadata_path)


def prepare_1000g_matrix(
    raw_dir: str | Path,
    processed_dir: str | Path,
    chrom: str = "22",
    download: bool = False,
    overwrite_download: bool = False,
    **kwargs,
) -> PreparedMatrix:
    """Prepare chr22 from downloaded or local 1000G Phase 3 files."""
    raw = Path(raw_dir)
    if download:
        paths = download_1000g_chr22(raw, overwrite=overwrite_download)
        vcf_path, panel_path = paths["vcf"], paths["panel"]
    else:
        vcf_name = Path(KGP_CHR_URLS[str(chrom)]).name
        panel_name = Path(KGP_PANEL_URL).name
        vcf_path = raw / vcf_name
        panel_path = raw / panel_name
    if not Path(vcf_path).exists():
        raise FileNotFoundError(f"Missing VCF: {vcf_path}. Re-run with --download or provide the file.")
    if not Path(panel_path).exists():
        raise FileNotFoundError(f"Missing sample panel: {panel_path}. Re-run with --download or provide the file.")
    return parse_vcf_to_matrix(vcf_path, panel_path, processed_dir, chrom=chrom, **kwargs)
