#!/usr/bin/env python3
"""Plot the STRE vs summary-stat QC comparison."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from PIL import JpegImagePlugin  # noqa: F401 - registers JPEG support for PDF export.
from PIL import PdfImagePlugin  # noqa: F401 - registers PDF export.


PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "gray": "#6B7280",
    "light_gray": "#E5E7EB",
    "black": "#111111",
}


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


FONTS = {
    "title": font(46, True),
    "subtitle": font(27),
    "axis": font(30, True),
    "tick": font(25),
    "cell": font(23, True),
    "note": font(24),
}


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return int(box[2] - box[0]), int(box[3] - box[1])


def centered(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, fnt: ImageFont.ImageFont, fill: str) -> None:
    w, h = text_size(draw, text, fnt)
    draw.text((x - w / 2, y - h / 2), text, font=fnt, fill=fill)


def save(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path.with_suffix(".png"))
    img.convert("RGB").save(path.with_suffix(".pdf"))


def pct(value) -> str:
    if pd.isna(value):
        return "N/R"
    return f"{100 * float(value):.1f}%"


def detection_matrix(matrix: pd.DataFrame, figures: Path) -> None:
    metrics = [
        ("clean_fpr", "Clean FPR"),
        ("uniform_chi_square_shift_recall", "Chi-square\nrecall"),
        ("allele_flip_recall", "Allele flip\nrecall"),
        ("maf_stat_mismatch_recall", "MAF/stat\nrecall"),
        ("row_swap_recall", "Row swap\nrecall"),
    ]
    width, height = 1900, 1050
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((80, 50), "STRE vs Summary-Statistic QC Tools", font=FONTS["title"], fill=PALETTE["black"])
    draw.text((82, 110), "Detection matrix; N/R means the tool was not successfully run", font=FONTS["subtitle"], fill=PALETTE["gray"])
    left, top = 340, 230
    cell_w, cell_h = 240, 145
    for j, (_, label) in enumerate(metrics):
        centered(draw, left + j * cell_w + cell_w / 2, top - 70, label, FONTS["tick"], PALETTE["black"])
    for i, row in matrix.iterrows():
        y = top + i * cell_h
        draw.text((70, y + 52), row["method"], font=FONTS["tick"], fill=PALETTE["black"])
        for j, (col, _) in enumerate(metrics):
            val = row[col]
            if pd.isna(val):
                color = (238, 238, 238)
                label = "N/R"
                fill = PALETTE["gray"]
            else:
                v = min(max(float(val), 0), 1)
                color = (int(245 - 175 * v), int(247 - 80 * v), int(250 - 35 * v))
                label = pct(v)
                fill = "white" if v > 0.70 else PALETTE["black"]
            x = left + j * cell_w
            draw.rectangle((x, y, x + cell_w, y + cell_h), fill=color, outline="white", width=3)
            centered(draw, x + cell_w / 2, y + cell_h / 2, label, FONTS["cell"], fill)
    draw.text((80, height - 72), "Third-party QC cells are N/R when package installation or execution was not completed; no results are fabricated.", font=FONTS["note"], fill=PALETTE["gray"])
    save(img, figures / "qc_detection_matrix")


def bar_precision_recall(comparison: pd.DataFrame, figures: Path) -> None:
    sub = comparison[(comparison["method"] == "STRE") & (comparison["condition"] != "clean")].copy()
    labels = sub["condition_label"].tolist()
    precision = sub["precision"].fillna(0).tolist()
    recall = sub["recall"].fillna(0).tolist()
    width, height = 1800, 1150
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((80, 50), "QC Comparison Precision and Recall", font=FONTS["title"], fill=PALETTE["black"])
    draw.text((82, 110), "Only STRE has completed metrics in this run; external QC tools are export-only", font=FONTS["subtitle"], fill=PALETTE["gray"])
    left, top, right, bottom = 180, 190, width - 80, height - 240
    draw.line((left, bottom, right, bottom), fill=PALETTE["black"], width=3)
    draw.line((left, top, left, bottom), fill=PALETTE["black"], width=3)
    for tick in [0, 0.25, 0.5, 0.75, 1.0]:
        y = bottom - tick * (bottom - top)
        draw.line((left - 8, y, right, y), fill=PALETTE["light_gray"], width=2)
        txt = pct(tick)
        tw, th = text_size(draw, txt, FONTS["tick"])
        draw.text((left - tw - 14, y - th / 2), txt, font=FONTS["tick"], fill=PALETTE["black"])
    group_w = (right - left) / len(labels)
    bar_w = group_w * 0.30
    for i, label in enumerate(labels):
        center = left + group_w * (i + 0.5)
        for offset, value, color in [(-bar_w * 0.55, precision[i], PALETTE["blue"]), (bar_w * 0.55, recall[i], PALETTE["orange"])]:
            x0 = center + offset - bar_w / 2
            x1 = center + offset + bar_w / 2
            y = bottom - value * (bottom - top)
            draw.rectangle((x0, y, x1, bottom), fill=color)
        centered(draw, center, bottom + 44, label.replace(" ", "\n", 1), FONTS["tick"], PALETTE["black"])
    draw.rectangle((left + 30, height - 122, left + 62, height - 100), fill=PALETTE["blue"])
    draw.text((left + 78, height - 128), "Precision", font=FONTS["tick"], fill=PALETTE["black"])
    draw.rectangle((left + 240, height - 122, left + 272, height - 100), fill=PALETTE["orange"])
    draw.text((left + 288, height - 128), "Recall", font=FONTS["tick"], fill=PALETTE["black"])
    draw.text((80, height - 58), "MungeSumstats, CheckSumStats, and DENTIST were not run successfully, so their precision/recall are not shown.", font=FONTS["note"], fill=PALETTE["gray"])
    save(img, figures / "qc_precision_recall_by_error")


def fpr_by_method(matrix: pd.DataFrame, figures: Path) -> None:
    labels = matrix["method"].tolist()
    values = matrix["clean_fpr"].tolist()
    width, height = 1500, 950
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((80, 50), "Clean FPR by Method", font=FONTS["title"], fill=PALETTE["black"])
    draw.text((82, 110), "N/R indicates export-only tool status", font=FONTS["subtitle"], fill=PALETTE["gray"])
    left, top, right, bottom = 170, 185, width - 80, height - 210
    draw.line((left, bottom, right, bottom), fill=PALETTE["black"], width=3)
    draw.line((left, top, left, bottom), fill=PALETTE["black"], width=3)
    y_max = 0.01
    for tick in [0, 0.0025, 0.005, 0.0075, 0.01]:
        y = bottom - tick / y_max * (bottom - top)
        draw.line((left - 8, y, right, y), fill=PALETTE["light_gray"], width=2)
        txt = pct(tick)
        tw, th = text_size(draw, txt, FONTS["tick"])
        draw.text((left - tw - 14, y - th / 2), txt, font=FONTS["tick"], fill=PALETTE["black"])
    group_w = (right - left) / len(labels)
    for i, (label, value) in enumerate(zip(labels, values)):
        center = left + group_w * (i + 0.5)
        if pd.isna(value):
            centered(draw, center, (top + bottom) / 2, "N/R", FONTS["cell"], PALETTE["gray"])
        else:
            h = min(float(value) / y_max, 1) * (bottom - top)
            draw.rectangle((center - group_w * 0.22, bottom - h, center + group_w * 0.22, bottom), fill=PALETTE["blue"])
        centered(draw, center, bottom + 44, label, FONTS["tick"], PALETTE["black"])
    draw.text((80, height - 58), "Clean precision/recall are undefined; clean FPR and false flags are the clean-data metrics.", font=FONTS["note"], fill=PALETTE["gray"])
    save(img, figures / "qc_fpr_by_method")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qc-output", default="outputs/1000g_stre_medium/qc_comparison")
    return p


def main() -> int:
    args = parser().parse_args()
    qc = Path(args.qc_output)
    figures = qc / "figures"
    comparison = pd.read_csv(qc / "metrics/qc_tool_comparison.csv")
    matrix = pd.read_csv(qc / "metrics/qc_detection_matrix.csv")
    detection_matrix(matrix, figures)
    bar_precision_recall(comparison, figures)
    fpr_by_method(matrix, figures)
    print(f"Wrote QC figures to {figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
