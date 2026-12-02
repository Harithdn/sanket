#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The Sanket contributors (Team Winging It)
# SPDX-License-Identifier: MIT
"""Build and validate the three-page Data Science AAT dataset report.

The source of truth is the measured project report ``Dataset report - Sanket.pdf``.
This condensed edition keeps its dataset facts, explicitly preserves its no-imputation
policy, and redraws the analysis as compact vector figures. The two institutional marks
on the cover are reused from the source report; all other graphics are drawn here.

Requirements: reportlab, pymupdf and DejaVu fonts.

    python Research_paper/Final/build_dataset_report_ds_aat.py
    python Research_paper/Final/build_dataset_report_ds_aat.py --check
"""

from __future__ import annotations

import argparse
import io
import math
from pathlib import Path

import pymupdf
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE = Path(__file__).resolve().parent
SOURCE_PDF = HERE / "Dataset report - Sanket.pdf"
OUT_PDF = HERE / "dataset_report_DS_AAT.pdf"
PAGE_W, PAGE_H = A4

PAPER_TITLE = (
    "Explainable AI for District-Level Prediction of Medium-Range "
    "Weather Forecast Busts over India"
)
DEPARTMENT = "DEPARTMENT OF ARTIFICIAL INTELLIGENCE & MACHINE LEARNING"
AAT_LINE = "TOWARDS FULFILLMENT OF AAT COMPONENT, DATA SCIENCE, 22AI51"
REPORT_DATE = "02 December 2026"
AUTHORS = "D N Harith (1DS24AI012), Dhanush Thota (1DS24AI057)"

NAVY = colors.HexColor("#15364A")
TEAL = colors.HexColor("#147D78")
TEAL_DARK = colors.HexColor("#0D5D59")
TEAL_LIGHT = colors.HexColor("#DDF0ED")
ORANGE = colors.HexColor("#C8732D")
ORANGE_LIGHT = colors.HexColor("#F8EBDD")
INK = colors.HexColor("#24343E")
SLATE = colors.HexColor("#53656F")
MUTED = colors.HexColor("#74848D")
GRID = colors.HexColor("#D8E1E5")
PALE = colors.HexColor("#F3F7F8")
WHITE = colors.white
DANGER = colors.HexColor("#A54B4B")

MARGIN = 36
CONTENT_W = PAGE_W - 2 * MARGIN
COL_GAP = 14
COL_W = (CONTENT_W - COL_GAP) / 2
RIGHT_X = MARGIN + COL_W + COL_GAP

FONT = "DVS"
FONT_BOLD = "DVS-Bold"
SERIF = "DVSerif"
SERIF_BOLD = "DVSerif-Bold"
MONO = "DVMono"


def register_fonts() -> None:
    """Register Unicode fonts so mathematical notation survives PDF extraction."""
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/dejavu"),
        Path.home() / ".local/share/fonts",
    ]
    files = {
        FONT: "DejaVuSans.ttf",
        FONT_BOLD: "DejaVuSans-Bold.ttf",
        SERIF: "DejaVuSerif.ttf",
        SERIF_BOLD: "DejaVuSerif-Bold.ttf",
        MONO: "DejaVuSansMono.ttf",
    }
    for name, filename in files.items():
        path = next((d / filename for d in candidates if (d / filename).exists()), None)
        if path is None:
            raise SystemExit(f"Missing {filename}; install DejaVu fonts to build this report")
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=FONT_BOLD, italic=FONT, boldItalic=FONT_BOLD)
    pdfmetrics.registerFontFamily(
        SERIF, normal=SERIF, bold=SERIF_BOLD, italic=SERIF, boldItalic=SERIF_BOLD
    )


def style(
    name: str,
    size: float = 7.7,
    leading: float | None = None,
    font: str = FONT,
    color: colors.Color = INK,
    align: int = TA_LEFT,
) -> ParagraphStyle:
    return ParagraphStyle(
        name,
        fontName=font,
        fontSize=size,
        leading=leading or size * 1.34,
        textColor=color,
        alignment=align,
        spaceBefore=0,
        spaceAfter=0,
    )


STYLES: dict[str, ParagraphStyle] = {}


def make_styles() -> None:
    STYLES.update(
        body=style("body", 7.55, 10.2),
        small=style("small", 6.75, 8.8, color=SLATE),
        tiny=style("tiny", 5.9, 7.3, color=SLATE),
        bullet=ParagraphStyle(
            "bullet", parent=style("bullet-base", 7.05, 9.35), leftIndent=8, firstLineIndent=-7
        ),
        formula=style("formula", 7.25, 10.0, font=FONT),
        formula_small=style("formula-small", 6.65, 8.9, font=FONT),
        cell=style("cell", 6.45, 8.0),
        cell_center=style("cell-center", 6.45, 8.0, align=TA_CENTER),
        cell_head=style("cell-head", 6.2, 7.5, font=FONT_BOLD, color=WHITE),
        cell_head_center=style("cell-head-center", 6.2, 7.5, font=FONT_BOLD, color=WHITE, align=TA_CENTER),
        caption=style("caption", 6.2, 7.8, color=SLATE),
    )


def y(top: float) -> float:
    return PAGE_H - top


def rect(c: canvas.Canvas, x: float, top: float, w: float, h: float, **kwargs) -> None:
    fill = kwargs.get("fill", WHITE)
    stroke = kwargs.get("stroke", None)
    radius = kwargs.get("radius", 0)
    c.saveState()
    if fill is not None:
        c.setFillColor(fill)
    if stroke is not None:
        c.setStrokeColor(stroke)
        c.setLineWidth(kwargs.get("line_width", 0.6))
    c.roundRect(x, y(top + h), w, h, radius, stroke=int(stroke is not None), fill=int(fill is not None))
    c.restoreState()


def line(c: canvas.Canvas, x1: float, top1: float, x2: float, top2: float, color=GRID, width=0.6, dash=None) -> None:
    c.saveState()
    c.setStrokeColor(color)
    c.setLineWidth(width)
    if dash:
        c.setDash(dash)
    c.line(x1, y(top1), x2, y(top2))
    c.restoreState()


def txt(
    c: canvas.Canvas,
    x: float,
    baseline_top: float,
    text: str,
    size: float = 7,
    font: str = FONT,
    color: colors.Color = INK,
    align: str = "left",
) -> None:
    c.saveState()
    c.setFillColor(color)
    c.setFont(font, size)
    if align == "center":
        c.drawCentredString(x, y(baseline_top), text)
    elif align == "right":
        c.drawRightString(x, y(baseline_top), text)
    else:
        c.drawString(x, y(baseline_top), text)
    c.restoreState()


def para(c: canvas.Canvas, text: str, x: float, top: float, w: float, kind="body", max_h: float | None = None) -> float:
    p = Paragraph(text, STYLES[kind])
    _, h = p.wrap(w, PAGE_H)
    if max_h is not None and h > max_h + 0.1:
        raise ValueError(f"Paragraph exceeds {max_h:.1f} pt: {h:.1f} pt: {text[:70]}")
    p.drawOn(c, x, y(top + h))
    return h


def circle(c: canvas.Canvas, cx: float, top_cy: float, r: float, fill, stroke=None, width=0.5) -> None:
    c.saveState()
    c.setFillColor(fill)
    if stroke:
        c.setStrokeColor(stroke)
        c.setLineWidth(width)
    c.circle(cx, y(top_cy), r, stroke=int(stroke is not None), fill=1)
    c.restoreState()


def section(c: canvas.Canvas, number: str, title: str, x: float, top: float, w: float) -> float:
    rect(c, x, top, 23, 14, fill=TEAL, radius=2)
    txt(c, x + 11.5, top + 10.2, number, 6.6, FONT_BOLD, WHITE, "center")
    txt(c, x + 29, top + 10.6, title.upper(), 8.4, FONT_BOLD, NAVY)
    line(c, x, top + 19, x + w, top + 19, GRID, 0.65)
    return top + 25


def panel(c: canvas.Canvas, x: float, top: float, w: float, h: float, title: str, subtitle: str | None = None) -> None:
    rect(c, x, top, w, h, fill=WHITE, stroke=GRID, radius=3, line_width=0.55)
    txt(c, x + 8, top + 13, title, 7.1, FONT_BOLD, NAVY)
    if subtitle:
        txt(c, x + 8, top + 24, subtitle, 5.6, FONT, MUTED)


def table(
    c: canvas.Canvas,
    rows: list[list[str]],
    x: float,
    top: float,
    widths: list[float],
    center_cols: set[int] | None = None,
    font_kind: str = "cell",
    paddings: tuple[float, float] = (3.0, 3.0),
) -> float:
    center_cols = center_cols or set()
    cooked = []
    for ri, row in enumerate(rows):
        line_cells = []
        for ci, value in enumerate(row):
            if ri == 0:
                kind = "cell_head_center" if ci in center_cols else "cell_head"
            else:
                kind = "cell_center" if ci in center_cols else font_kind
            line_cells.append(Paragraph(value, STYLES[kind]))
        cooked.append(line_cells)
    t = Table(cooked, colWidths=widths, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), paddings[0]),
        ("RIGHTPADDING", (0, 0), (-1, -1), paddings[0]),
        ("TOPPADDING", (0, 0), (-1, -1), paddings[1]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), paddings[1]),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, NAVY),
        ("LINEBELOW", (0, 1), (-1, -2), 0.35, GRID),
        ("BOX", (0, 0), (-1, -1), 0.5, GRID),
    ]
    for ri in range(2, len(rows), 2):
        commands.append(("BACKGROUND", (0, ri), (-1, ri), PALE))
    t.setStyle(TableStyle(commands))
    _, h = t.wrap(sum(widths), PAGE_H)
    t.drawOn(c, x, y(top + h))
    return h


def formula_box(c: canvas.Canvas, x: float, top: float, w: float, h: float, title: str, body: str, small=False) -> None:
    rect(c, x, top, w, h, fill=PALE, stroke=GRID, radius=3, line_width=0.45)
    rect(c, x, top, 3, h, fill=TEAL, radius=1.5)
    txt(c, x + 10, top + 13, title.upper(), 6.3, FONT_BOLD, TEAL_DARK)
    para(c, body, x + 10, top + 20, w - 18, "formula_small" if small else "formula", max_h=h - 24)


def kpi_row(c: canvas.Canvas, items: list[tuple[str, str]], top: float) -> None:
    gap = 7
    w = (CONTENT_W - gap * (len(items) - 1)) / len(items)
    for i, (value, label) in enumerate(items):
        x = MARGIN + i * (w + gap)
        rect(c, x, top, w, 42, fill=PALE, stroke=GRID, radius=3, line_width=0.45)
        rect(c, x, top, w, 3, fill=TEAL if i % 2 == 0 else NAVY, radius=1.5)
        txt(c, x + w / 2, top + 21, value, 10.8 if len(value) < 12 else 8.7, FONT_BOLD, NAVY, "center")
        txt(c, x + w / 2, top + 34, label, 5.65, FONT, SLATE, "center")


def report_header(c: canvas.Canvas, section_no: str, title: str, subtitle: str) -> None:
    rect(c, 0, 0, PAGE_W, 6, fill=TEAL)
    txt(c, MARGIN, 25, "SANKET  /  DATA SCIENCE 22AI51", 6.3, FONT_BOLD, TEAL_DARK)
    txt(c, PAGE_W - MARGIN, 25, "DATASET REPORT  •  AAT", 6.3, FONT_BOLD, SLATE, "right")
    txt(c, MARGIN, 53, f"{section_no}   {title}", 16.5, FONT_BOLD, NAVY)
    txt(c, MARGIN, 72, subtitle, 6.8, FONT, SLATE)
    line(c, MARGIN, 84, PAGE_W - MARGIN, 84, NAVY, 0.8)


def report_footer(c: canvas.Canvas, page_number: int) -> None:
    line(c, MARGIN, 810, PAGE_W - MARGIN, 810, GRID, 0.55)
    txt(c, MARGIN, 825, "Source: measured values in Dataset report – Sanket and backend/data; not live model scores.", 5.45, FONT, MUTED)
    txt(c, PAGE_W - MARGIN, 825, f"{page_number} / 3", 5.8, FONT_BOLD, SLATE, "right")


def cover_logos() -> list[ImageReader]:
    if not SOURCE_PDF.exists():
        raise SystemExit(f"Source report not found: {SOURCE_PDF}")
    doc = pymupdf.open(SOURCE_PDF)
    images = []
    for image in doc[0].get_images(full=True)[:2]:
        payload = doc.extract_image(image[0])["image"]
        images.append(ImageReader(io.BytesIO(payload)))
    if len(images) != 2:
        raise SystemExit("Could not extract both institutional marks from the source cover")
    return images


def draw_cover(c: canvas.Canvas) -> None:
    crest, shield = cover_logos()
    rect(c, 26, 20, PAGE_W - 52, PAGE_H - 40, fill=WHITE, stroke=NAVY, line_width=0.85)
    rect(c, 26, 20, PAGE_W - 52, 5, fill=TEAL)
    c.drawImage(shield, 43, y(91), width=48, height=52, preserveAspectRatio=True, mask="auto")
    c.drawImage(crest, PAGE_W - 91, y(91), width=48, height=56, preserveAspectRatio=True, mask="auto")

    txt(c, PAGE_W / 2, 54, "DAYANANDA SAGAR COLLEGE OF ENGINEERING", 12.8, SERIF_BOLD, NAVY, "center")
    txt(c, PAGE_W / 2, 69, "(An Autonomous Institute affiliated to Visvesvaraya Technological University (VTU), Belagavi)", 5.9, SERIF, INK, "center")
    txt(c, PAGE_W / 2, 80, "Approved by AICTE & UGC  •  NAAC ‘A’ grade  •  ISO 9001–2015 Certified Institution", 6.0, SERIF, INK, "center")
    txt(c, PAGE_W / 2, 93, "Shavige Malleshwara Hills, Kumaraswamy Layout, Bengaluru–560 111, India", 6.4, SERIF, INK, "center")
    line(c, 89, 108, PAGE_W - 89, 108, GRID, 0.7)
    txt(c, PAGE_W / 2, 127, DEPARTMENT, 9.1, FONT_BOLD, NAVY, "center")
    txt(c, PAGE_W / 2, 148, "ACADEMIC YEAR 2026–27", 6.3, FONT_BOLD, TEAL_DARK, "center")

    rect(c, PAGE_W / 2 - 63, 181, 126, 25, fill=NAVY, radius=12.5)
    txt(c, PAGE_W / 2, 198, "DATASET REPORT", 8.3, FONT_BOLD, WHITE, "center")
    txt(c, PAGE_W / 2, 229, "Assignment report on", 8.0, SERIF, SLATE, "center")

    title_style = style("cover-title", 18.8, 25.2, SERIF_BOLD, NAVY, TA_CENTER)
    p = Paragraph(
        "Explainable AI for District-Level<br/>Prediction of Medium-Range Weather<br/>Forecast Busts over India",
        title_style,
    )
    _, title_h = p.wrap(PAGE_W - 112, 120)
    p.drawOn(c, 56, y(251 + title_h))

    rect(c, 79, 359, PAGE_W - 158, 61, fill=TEAL_LIGHT, stroke=TEAL, radius=4, line_width=0.65)
    txt(c, PAGE_W / 2, 382, "TOWARDS FULFILLMENT OF AAT COMPONENT,", 8.2, FONT_BOLD, TEAL_DARK, "center")
    txt(c, PAGE_W / 2, 402, "DATA SCIENCE, 22AI51", 11.0, FONT_BOLD, TEAL_DARK, "center")

    txt(c, PAGE_W / 2, 461, "SUBMITTED BY", 7.1, FONT_BOLD, SLATE, "center")
    txt(c, 171, 483, "STUDENT NAME", 6.0, FONT_BOLD, MUTED, "center")
    txt(c, 421, 483, "USN", 6.0, FONT_BOLD, MUTED, "center")
    for row_top, name, usn in [(491, "D N Harith", "1DS24AI012"), (522, "Dhanush Thota", "1DS24AI057")]:
        rect(c, 107, row_top, PAGE_W - 214, 25, fill=PALE, radius=3)
        txt(c, 171, row_top + 17, name, 9.1, SERIF_BOLD, INK, "center")
        txt(c, 421, row_top + 17, usn, 8.8, MONO, NAVY, "center")

    txt(c, PAGE_W / 2, 586, "GUIDED BY", 6.6, FONT_BOLD, SLATE, "center")
    txt(c, PAGE_W / 2, 607, "Dr. Kusumika Krori Dutta", 9.4, SERIF_BOLD, INK, "center")
    txt(c, PAGE_W / 2, 624, "Department of Artificial Intelligence & Machine Learning, DSCE", 6.7, SERIF, SLATE, "center")

    rect(c, PAGE_W / 2 - 79, 652, 158, 28, fill=WHITE, stroke=GRID, radius=14, line_width=0.55)
    txt(c, PAGE_W / 2, 670, f"DATE  •  {REPORT_DATE}", 7.4, FONT_BOLD, NAVY, "center")

    line(c, 89, 714, PAGE_W - 89, 714, GRID, 0.7)
    txt(c, PAGE_W / 2, 740, "VISVESVARAYA TECHNOLOGICAL UNIVERSITY", 8.3, SERIF_BOLD, NAVY, "center")
    txt(c, PAGE_W / 2, 757, "Jnanasangama, Belagavi–590018, Karnataka, India", 7.0, SERIF, INK, "center")
    txt(c, PAGE_W / 2, 781, "2026–27", 8.0, SERIF_BOLD, TEAL_DARK, "center")


def draw_pipeline(c: canvas.Canvas, x: float, top: float, w: float, h: float) -> None:
    panel(c, x, top, w, h, "Fig. 1  Acquisition → analysis-ready paired data", "One schema, one UTC day and one district weight table on both sides")
    gap = 6
    box_w = (w - 16 - gap) / 2
    left = x + 8
    right = left + box_w + gap
    for bx, heading, detail in [
        (left, "GEFSv12  •  5 members", "GRIB2 / 00 UTC / 3-hourly"),
        (right, "ERA5  •  verification", "NetCDF / common UTC day"),
    ]:
        rect(c, bx, top + 31, box_w, 25, fill=PALE, stroke=GRID, radius=2, line_width=0.4)
        txt(c, bx + box_w / 2, top + 42, heading, 5.8, FONT_BOLD, NAVY, "center")
        txt(c, bx + box_w / 2, top + 52, detail, 5.1, FONT, SLATE, "center")
    txt(c, x + w / 2, top + 65, "↓", 9, FONT_BOLD, TEAL, "center")
    rect(c, x + 8, top + 69, w - 16, 21, fill=TEAL_LIGHT, radius=2)
    txt(c, x + w / 2, top + 83, "Area-weight  →  derive units  →  pair by district / variable / day / lead", 5.5, FONT_BOLD, TEAL_DARK, "center")
    txt(c, x + w / 2, top + 98, "↓", 9, FONT_BOLD, TEAL, "center")
    rect(c, x + 8, top + 102, w - 16, 20, fill=NAVY, radius=2)
    txt(c, x + w / 2, top + 116, "Validate  →  chronological split  →  Parquet + lineage", 5.7, FONT_BOLD, WHITE, "center")


def draw_coverage(c: canvas.Canvas, x: float, top: float, w: float, h: float) -> None:
    panel(c, x, top, w, h, "Fig. 2  Structural availability by lead day", "Archived 2019 sample; teal = available, grey = outside archive lead limit")
    labels = ["Temperature", "Humidity", "Rainfall", "MSL pressure", "Water vapour", "10 m wind", "Soil moisture"]
    available = [10, 10, 10, 10, 10, 5, 3]
    grid_x = x + 76
    grid_w = w - 88
    cell_w = grid_w / 10
    grid_top = top + 42
    row_h = 8.6
    for day in range(1, 11):
        txt(c, grid_x + (day - 0.5) * cell_w, top + 37, str(day), 4.8, FONT_BOLD, MUTED, "center")
    txt(c, x + 9, top + 37, "VARIABLE  /  DAY", 4.6, FONT_BOLD, MUTED)
    for ri, (label, days) in enumerate(zip(labels, available)):
        rt = grid_top + ri * row_h
        txt(c, x + 9, rt + 6.3, label, 4.95, FONT, INK)
        for day in range(1, 11):
            fill = TEAL if day <= days else colors.HexColor("#E8EDEF")
            rect(c, grid_x + (day - 1) * cell_w + 0.55, rt, cell_w - 1.1, row_h - 1.25, fill=fill, radius=0.8)
    txt(c, x + 9, top + h - 7, "Wind: 50% null  •  soil: 70% null  •  all reforecast cells: 14.2% null", 5.05, FONT_BOLD, SLATE)


def draw_split(c: canvas.Canvas, x: float, top: float, w: float, h: float) -> None:
    panel(c, x, top, w, h, "Chronological split + leakage guard", "Training-only fitting; segment widths are schematic")
    bar_x = x + 9
    bar_w = w - 18
    bar_top = top + 38
    segments = [
        (0.68, TEAL, "TRAIN  2000–2016", "6,193 cycles"),
        (0.15, ORANGE, "TEST 2017", "365 cycles"),
        (0.17, colors.HexColor("#A8B6BD"), "ARCHIVE", "2018–19"),
    ]
    cursor = bar_x
    for fraction, color, heading, detail in segments:
        sw = bar_w * fraction
        rect(c, cursor, bar_top, sw, 23, fill=color)
        txt(c, cursor + sw / 2, bar_top + 10, heading, 5.2 if sw > 50 else 4.4, FONT_BOLD, WHITE, "center")
        txt(c, cursor + sw / 2, bar_top + 19, detail, 4.6, FONT, WHITE, "center")
        cursor += sw
    txt(c, x + 9, top + 75, "Validation: within 2000–2016  •  30-day OOF blocks  •  10-day embargo at boundaries", 5.25, FONT, SLATE)
    txt(c, x + 9, top + 87, "2018–2019 remain archived and unused; they are the next held-out evaluation.", 5.25, FONT, SLATE)


def draw_dataset_page(c: canvas.Canvas) -> None:
    report_header(
        c,
        "01",
        "DATASET & PREPROCESSING",
        "District-level forecast verification data  •  sources, schema, cleaning and leakage controls",
    )
    kpi_row(
        c,
        [
            ("2000–2019", "20-YEAR REForecast ARCHIVE".upper()),
            ("666", "GADM 4.1 DISTRICTS"),
            ("7,288 / 7,305", "CYCLES PRESENT • 99.77%"),
            ("0.25°  /  D1–10", "COMMON GRID / LEAD RANGE"),
            ("5", "ARCHIVED ENSEMBLE MEMBERS"),
        ],
        98,
    )

    content_top = section(c, "1", "Dataset used & details", MARGIN, 154, CONTENT_W)
    source_rows = [
        ["Component", "Source and scope", "Purpose"],
        ["Forecast", "NOAA GEFSv12 reforecast, AWS Open Data; 00 UTC, 2000–2019, 5 members, 12 fields, 3-hourly to 240 h", "Training and calibration forecasts"],
        ["Verification", "ERA5 reanalysis (Copernicus CDS; Open-Meteo for recent days), reduced on the same grid and UTC day", "Observed truth, errors and bust labels"],
        ["Geography", "GADM 4.1: 666 districts; 10,373 district–cell overlaps across 4,902 cells; SRTM elevation descriptors", "Area weights, map geometry and static features"],
        ["Covariates", "NOAA PSL MJO/OMI; ERA5 + GEFS land–sea masks; NASA MERRA-2 paired-product comparison", "MJO features, sea masking and truth uncertainty"],
    ]
    source_h = table(c, source_rows, MARGIN, content_top, [67, 310, CONTENT_W - 377], center_cols=set())
    para(
        c,
        "<b>Canonical unit:</b> one row = district × variable × valid UTC date × value type × ensemble member × lead. "
        "The 20-column schema retains identifiers, source lineage and verification status; units are canonical by variable. "
        "Eight surface fields are stored; seven receive bust labels, while wind direction remains an input. Z500, CAPE and CIN are grid-only CNN channels.",
        MARGIN,
        content_top + source_h + 5,
        CONTENT_W,
        "small",
        max_h=28,
    )

    columns_top = content_top + source_h + 41
    left_top = section(c, "2", "Variables & calculations", MARGIN, columns_top, COL_W)
    variable_rows = [
        ["Surface field", "Unit", "Leads", "Role"],
        ["Temperature", "°C", "1–10", "Label"],
        ["Relative humidity", "%RH", "1–10", "Label"],
        ["Daily rainfall", "mm/day", "1–10", "Label"],
        ["MSL pressure", "hPa", "1–10", "Label"],
        ["Column water vapour", "kg/m²", "1–10", "Label"],
        ["Wind speed", "m/s", "1–5", "Label"],
        ["Wind direction", "degrees", "1–5", "Input"],
        ["Soil moisture", "% vol.", "1–3", "Label"],
    ]
    variable_h = table(
        c,
        variable_rows,
        MARGIN,
        left_top,
        [COL_W - 125, 43, 37, 45],
        center_cols={1, 2, 3},
        paddings=(2.5, 2.0),
    )
    formula_box(
        c,
        MARGIN,
        left_top + variable_h + 7,
        COL_W,
        78,
        "District area-weighted mean (both GEFS and ERA5)",
        "w<sub>dc</sub> = A(P<sub>d</sub> ∩ C<sub>c</sub>) / Σ<sub>j</sub>A(P<sub>d</sub> ∩ C<sub>j</sub>), &nbsp; Σ<sub>c</sub>w<sub>dc</sub> = 1<br/>"
        "x̄<sub>d,t</sub> = Σ<sub>c</sub> w<sub>dc</sub>x<sub>c,t</sub> &nbsp;&nbsp; (10,373 weights; median 14 cells/district)<br/>"
        "Daily accumulation window: <b>(t − 24 h, t]</b>; stamp by valid_time − 1 h.",
        small=True,
    )
    draw_split(c, MARGIN, left_top + variable_h + 92, COL_W, 98)

    right_top = section(c, "3", "Preprocessing & validation", RIGHT_X, columns_top, COL_W)
    draw_pipeline(c, RIGHT_X, right_top, COL_W, 126)
    coverage_top = right_top + 133
    draw_coverage(c, RIGHT_X, coverage_top, COL_W, 120)
    missing_top = coverage_top + 127
    formula_box(
        c,
        RIGHT_X,
        missing_top,
        COL_W,
        80,
        "Imputation decision: median fill considered, not applied",
        "m<sub>g</sub> = median{x<sub>i</sub> : i ∈ g, x<sub>i</sub> observed}; &nbsp; <b>no x<sub>i</sub> is replaced by m<sub>g</sub>.</b><br/>"
        "Policy: x̂<sub>i</sub> = x<sub>i</sub> if observed; <b>∅ (row absent)</b> otherwise.<br/>"
        "Missingness rate: r<sub>v</sub> = N<sub>missing,v</sub>/N.<br/>"
        "Completeness: n<sub>c</sub> = 666 × 5 × 10 = <b>33,300</b>; otherwise the cycle is rejected.",
        small=True,
    )
    clean_top = missing_top + 87
    txt(c, RIGHT_X, clean_top + 9, "CLEANING RULES THAT PRESERVE THE SIGNAL", 6.35, FONT_BOLD, NAVY)
    bullets = [
        "<b>Range checks:</b> drop only corrupt members; genuine extremes remain because the label lives in the tail.",
        "<b>Deduplication:</b> newest non-provisional source wins; quarantined or retired batches are refused before frame building.",
        "<b>Physical consistency:</b> derive RH/wind after district means; exclude soil pairs when sea &gt;5%; use Δθ = min(|θ<sub>f</sub>−θ<sub>o</sub>|, 360°−|θ<sub>f</sub>−θ<sub>o</sub>|).",
        "<b>Leakage control:</b> observation-derived inputs are banned; train-only fitting and the Day-10 embargo are enforced.",
    ]
    cursor = clean_top + 15
    for bullet in bullets:
        h = para(c, "• " + bullet, RIGHT_X, cursor, COL_W, "bullet", max_h=20)
        cursor += h + 2.1

    if cursor > 801:
        raise ValueError(f"Dataset page content overflow: {cursor:.1f}")
    report_footer(c, 2)


def draw_formula_ribbon(c: canvas.Canvas, top: float) -> None:
    gap = 7
    w = (CONTENT_W - 3 * gap) / 4
    items = [
        (
            "ENSEMBLE + BIAS",
            "μ = (1/M)Σ<sub>m</sub>f<sub>m</sub><br/>b<sub>g</sub> = (1/n<sub>g</sub>)Σ<sub>train,g</sub>(μ−y)<br/><font size='5.4'>g = district × variable × lead × month; back off if n<sub>g</sub> &lt;30</font>",
        ),
        (
            "CORRECTED ERROR",
            "ẽ = |μ − y − b<sub>g</sub>|<br/>e = |μ − y|<br/><font size='5.4'>Bias removal precedes Label-v2; raw error remains available for diagnostics.</font>",
        ),
        (
            "BUST LABEL",
            "τ<sub>v</sub> = Q<super>train</super><sub>0.90</sub>(ẽ<sub>v</sub>)<br/>y<sub>bust</sub> = 1[ẽ &gt; τ<sub>v</sub>]<br/><font size='5.4'>Variable-specific training quantile; never fitted on held-out rows.</font>",
        ),
        (
            "SUMMARY METRICS",
            "MAE = (1/n)Σ|μ−y|<br/>RMSE = √[(1/n)Σ(μ−y)²]<br/><font size='5.4'>Bias = (1/n)Σ(μ−y); negative humidity bias means forecast is drier.</font>",
        ),
    ]
    for i, (title, body) in enumerate(items):
        x = MARGIN + i * (w + gap)
        formula_box(c, x, top, w, 72, title, body, small=True)


def draw_lead_charts(c: canvas.Canvas, x: float, top: float, w: float, h: float) -> None:
    panel(c, x, top, w, h, "Fig. 3  Forecast error by lead day — archived 2019 paired sample", "MAE of ensemble mean against ERA5; each panel uses its own y-scale")
    series = [
        ("Temperature (°C)", [1.70, 1.77, 1.74, 1.83, 1.80, 1.84, 1.91, 1.83, 1.87, 1.86], TEAL),
        ("Rainfall (mm/day)", [4.59, 4.60, 5.11, 5.11, 4.82, 5.31, 5.71, 6.59, 5.53, 5.64], ORANGE),
        ("Humidity (%RH)", [10.8, 10.8, 10.6, 10.7, 10.6, 10.9, 11.6, 11.7, 11.8, 11.4], NAVY),
        ("Wind speed (m/s)", [0.82, 0.91, 1.02, 1.03, 1.05], TEAL_DARK),
    ]
    gap = 9
    pw = (w - 16 - 3 * gap) / 4
    for i, (name, values, color) in enumerate(series):
        px = x + 8 + i * (pw + gap)
        plot_left = px + 18
        plot_right = px + pw - 4
        plot_top = top + 50
        plot_bottom = top + h - 27
        if len(values) == 5:
            rect(c, plot_left + (plot_right - plot_left) * 0.55, plot_top, (plot_right - plot_left) * 0.45, plot_bottom - plot_top, fill=PALE)
            txt(c, plot_right - 2, plot_top + 10, "NO ARCHIVE", 4.1, FONT_BOLD, MUTED, "right")
        txt(c, px + pw / 2, top + 40, name, 5.9, FONT_BOLD, NAVY, "center")
        lo, hi = min(values), max(values)
        pad = max((hi - lo) * 0.18, hi * 0.03)
        lo, hi = max(0, lo - pad), hi + pad
        for frac in [0, 0.5, 1]:
            yy = plot_bottom - frac * (plot_bottom - plot_top)
            line(c, plot_left, yy, plot_right, yy, GRID, 0.35)
        points = []
        for j, value in enumerate(values):
            day = j + 1
            xx = plot_left + (day - 1) / 9 * (plot_right - plot_left)
            yy = plot_bottom - (value - lo) / (hi - lo) * (plot_bottom - plot_top)
            points.append((xx, yy))
            circle(c, xx, yy, 1.45, color)
            if j:
                line(c, points[j - 1][0], points[j - 1][1], xx, yy, color, 1.15)
        txt(c, plot_left - 2, plot_top + 2, f"{hi:.1f}", 4.3, FONT, MUTED, "right")
        txt(c, plot_left - 2, plot_bottom + 2, f"{lo:.1f}", 4.3, FONT, MUTED, "right")
        for day in ([1, 5, 10] if len(values) == 10 else [1, 3, 5]):
            xx = plot_left + (day - 1) / 9 * (plot_right - plot_left)
            txt(c, xx, plot_bottom + 10, str(day), 4.5, FONT, MUTED, "center")
        peak = max(range(len(values)), key=values.__getitem__)
        txt(c, points[peak][0], points[peak][1] - 5, f"{values[peak]:.2f}", 4.6, FONT_BOLD, color, "center")
    txt(c, x + w / 2, top + h - 8, "Rainfall peaks at Day 8; wind ends at Day 5; flatter temperature/humidity curves indicate persistent district bias.", 5.4, FONT, SLATE, "center")


def draw_quantile_chart(c: canvas.Canvas, x: float, top: float, w: float, h: float) -> None:
    panel(c, x, top, w, h, "Fig. 4  Heavy tails relative to each median", "Log scale; median error = 1× for every variable")
    names = ["Temp.", "Humidity", "Rainfall", "Pressure", "TCWV", "Wind"]
    med = [1.25, 9.11, 1.53, 0.88, 2.33, 0.66]
    p90 = [4.16, 23.57, 14.38, 2.98, 7.00, 2.19]
    p99 = [8.54, 37.57, 48.14, 6.37, 14.27, 4.77]
    circle(c, x + w - 91, top + 15, 2.2, TEAL)
    txt(c, x + w - 85, top + 17, "p90 / median", 4.7, FONT, SLATE)
    circle(c, x + w - 43, top + 15, 2.2, ORANGE)
    txt(c, x + w - 37, top + 17, "p99 / median", 4.7, FONT, SLATE)
    plot_left = x + 57
    plot_right = x + w - 30
    plot_top = top + 39
    row_h = 13.0

    def pos(value: float) -> float:
        return plot_left + math.log(value) / math.log(40) * (plot_right - plot_left)

    for tick in [1, 3, 10, 30]:
        xx = pos(tick)
        line(c, xx, plot_top - 3, xx, plot_top + 6 * row_h, GRID, 0.35, dash=[1.5, 1.5])
        txt(c, xx, plot_top + 6 * row_h + 10, f"{tick}×", 4.5, FONT, MUTED, "center")
    for i, name in enumerate(names):
        cy = plot_top + i * row_h + 4
        a, b = p90[i] / med[i], p99[i] / med[i]
        txt(c, x + 8, cy + 2, name, 5.25, FONT, INK)
        line(c, pos(a), cy, pos(b), cy, colors.HexColor("#BFCFD3"), 1.5)
        circle(c, pos(a), cy, 2.25, TEAL)
        circle(c, pos(b), cy, 2.25, ORANGE)
        txt(c, x + w - 6, cy + 2, f"{b:.1f}×", 4.8, FONT_BOLD, ORANGE, "right")


def draw_cleaning_chart(c: canvas.Canvas, x: float, top: float, w: float, h: float) -> None:
    panel(c, x, top, w, h, "Fig. 5  Measured cleaning effects", "Marker position after treatment; before = 100% on each row")
    items = [
        ("Humidity threshold", "27.6 → 10.4 %RH", 10.4 / 27.6),
        ("Wind-direction p90", "191.0° → 115.1°", 115.1 / 191.0),
        ("Wind spread p90", "118.0° → 55.0°", 55.0 / 118.0),
    ]
    start = top + 40
    for i, (name, raw, ratio) in enumerate(items):
        rt = start + i * 28
        txt(c, x + 8, rt, name, 5.5, FONT_BOLD, INK)
        txt(c, x + w - 8, rt, raw, 5.25, FONT, SLATE, "right")
        left = x + 16
        right = x + w - 45
        cy = rt + 12
        line(c, left, cy, right, cy, GRID, 2.2)
        line(c, left + ratio * (right - left), cy, right, cy, colors.HexColor("#C5D1D5"), 2.2)
        circle(c, right, cy, 2.4, colors.HexColor("#9DABB1"))
        circle(c, left + ratio * (right - left), cy, 2.7, TEAL)
        txt(c, x + w - 8, cy + 2, f"−{(1-ratio)*100:.0f}%", 5.1, FONT_BOLD, TEAL_DARK, "right")
    rect(c, x + 8, top + h - 27, w - 16, 19, fill=ORANGE_LIGHT, radius=2)
    txt(c, x + w / 2, top + h - 14, "Sea-covered soil: 100% fabricated busts → pair excluded when sea >5%", 5.05, FONT_BOLD, ORANGE, "center")


def draw_analysis_page(c: canvas.Canvas) -> None:
    report_header(
        c,
        "02",
        "STATISTICAL ANALYSIS",
        "Error distributions, lead-day behaviour, bust labels and measured effects of cleaning",
    )
    kpi_row(
        c,
        [
            ("6,120", "2019 PAIRED DISTRICT-DAYS"),
            ("14.2%", "STRUCTURAL NULL CELLS"),
            ("44.8%", "DRY RAINFALL OBSERVATIONS"),
            ("38.6%", "ANY-VARIABLE EVENT BUST*"),
        ],
        98,
    )
    txt(c, PAGE_W - MARGIN, 148, "*In-sample illustration; production held-out event rate is 43–49%.", 5.1, FONT, MUTED, "right")
    draw_formula_ribbon(c, 158)
    draw_lead_charts(c, MARGIN, 239, CONTENT_W, 143)

    table_title_top = 393
    txt(c, MARGIN, table_title_top + 10, "TABLE 1  FORECAST–OBSERVATION ERROR SUMMARY", 7.0, FONT_BOLD, NAVY)
    txt(c, PAGE_W - MARGIN, table_title_top + 10, "Archived 2019 sample; wind n=3,060, all others n=6,120", 5.3, FONT, MUTED, "right")
    stats_rows = [
        ["Variable", "Unit", "Bias", "MAE", "Median", "p90", "p99", "Maximum"],
        ["Temperature", "°C", "+0.64", "1.81", "1.25", "4.16", "8.54", "17.34"],
        ["Humidity", "%RH", "−9.04", "11.11", "9.11", "23.57", "37.57", "49.29"],
        ["Rainfall", "mm/day", "+0.25", "5.30", "1.53", "14.38", "48.14", "170.81"],
        ["MSL pressure", "hPa", "−0.62", "1.31", "0.88", "2.98", "6.37", "19.69"],
        ["Water vapour", "kg/m²", "−1.30", "3.20", "2.33", "7.00", "14.27", "34.95"],
        ["Wind speed", "m/s", "+0.71", "0.97", "0.66", "2.19", "4.77", "10.37"],
    ]
    stats_h = table(
        c,
        stats_rows,
        MARGIN,
        table_title_top + 17,
        [104, 47, 57, 57, 60, 60, 62, CONTENT_W - 447],
        center_cols={1, 2, 3, 4, 5, 6, 7},
        paddings=(2.4, 2.0),
    )
    para(
        c,
        "The p90 values describe this sample and illustrate the bust rule; operational thresholds and bias corrections are fitted on training cycles only. "
        "Rainfall is the most right-skewed variable, while humidity’s −9.04 %RH bias motivates correction before labelling.",
        MARGIN,
        table_title_top + 17 + stats_h + 4,
        CONTENT_W,
        "tiny",
        max_h=17,
    )

    charts_top = table_title_top + 17 + stats_h + 27
    draw_quantile_chart(c, MARGIN, charts_top, COL_W, 139)
    draw_cleaning_chart(c, RIGHT_X, charts_top, COL_W, 139)

    findings_top = charts_top + 148
    left_w = (CONTENT_W - 10) * 0.61
    right_w = CONTENT_W - 10 - left_w
    panel(c, MARGIN, findings_top, left_w, 102, "Interpretation")
    panel(c, MARGIN + left_w + 10, findings_top, right_w, 102, "Limitations")
    findings = [
        "<b>Rainfall:</b> p99 is 31.5× its median; variable-specific quantiles are safer than one fixed cutoff.",
        "<b>Lead response:</b> rainfall MAE rises from 4.59 (D1) to 6.59 (D8); temperature and humidity remain comparatively flat.",
        "<b>Label prevalence:</b> an event busts if any available variable crosses its threshold; do not treat 10% as the event base rate.",
    ]
    cursor = findings_top + 20
    for item in findings:
        hh = para(c, "• " + item, MARGIN + 8, cursor, left_w - 16, "bullet", max_h=24)
        cursor += hh + 2
    limits = [
        "Five archive members vs up to 31 operational: spread is noisy.",
        "ERA5 is reanalysis, not a gauge network; product disagreement bounds label certainty.",
        "Only 2017 is evaluated; 2018–2019 remain unused.",
        "Wind ends at Day 5 and soil moisture at Day 3.",
    ]
    cursor = findings_top + 20
    for item in limits:
        hh = para(c, "• " + item, MARGIN + left_w + 18, cursor, right_w - 16, "bullet", max_h=22)
        cursor += hh + 1.5
    if findings_top + 102 > 803:
        raise ValueError("Analysis page content overflow")
    report_footer(c, 3)


def build() -> None:
    register_fonts()
    make_styles()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(OUT_PDF), pagesize=A4, pageCompression=1)
    c.setTitle("dataset_report_DS_AAT")
    c.setAuthor(AUTHORS)
    c.setSubject("Three-page Data Science 22AI51 AAT dataset, preprocessing and statistical analysis report")
    c.setKeywords("Sanket, GEFSv12, ERA5, GADM, data science, AAT, 22AI51")
    draw_cover(c)
    c.showPage()
    draw_dataset_page(c)
    c.showPage()
    draw_analysis_page(c)
    c.showPage()
    c.save()


def check() -> None:
    doc = pymupdf.open(OUT_PDF)
    if len(doc) != 3:
        raise AssertionError(f"Expected exactly 3 pages, found {len(doc)}")
    if doc.metadata.get("title") != "dataset_report_DS_AAT":
        raise AssertionError(f"Unexpected PDF title: {doc.metadata.get('title')}")
    for i, page in enumerate(doc):
        if abs(page.rect.width - PAGE_W) > 0.1 or abs(page.rect.height - PAGE_H) > 0.1:
            raise AssertionError(f"Page {i+1} is not A4: {page.rect}")
        for block in page.get_text("blocks"):
            x0, top0, x1, bottom0 = block[:4]
            if x0 < -0.5 or top0 < -0.5 or x1 > PAGE_W + 0.5 or bottom0 > PAGE_H + 0.5:
                raise AssertionError(f"Out-of-page text on page {i+1}: {block[:4]}")
    cover = " ".join(doc[0].get_text().split())
    required = [
        "DAYANANDA SAGAR COLLEGE OF ENGINEERING",
        DEPARTMENT,
        PAPER_TITLE,
        "D N Harith",
        "1DS24AI012",
        "Dhanush Thota",
        "1DS24AI057",
        REPORT_DATE,
        AAT_LINE,
    ]
    for item in required:
        if item not in cover:
            raise AssertionError(f"Cover is missing required text: {item}")
    all_text = "\n".join(page.get_text() for page in doc)
    for item in ["33,300", "MAE", "RMSE", "median", "Fig. 5", "43–49%", "10-day embargo"]:
        if item not in all_text:
            raise AssertionError(f"Report is missing expected analysis content: {item}")
    if OUT_PDF.stat().st_size >= SOURCE_PDF.stat().st_size:
        raise AssertionError("Condensed report is not smaller in bytes than the source report")
    print(
        f"Validated {OUT_PDF}: {len(doc)} A4 pages, {OUT_PDF.stat().st_size:,} bytes; "
        f"title, cover fields, formulas, figures and analysis content present."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate the existing PDF without rebuilding")
    args = parser.parse_args()
    if not args.check:
        build()
    check()


if __name__ == "__main__":
    main()
