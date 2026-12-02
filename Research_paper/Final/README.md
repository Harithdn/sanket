<!--
SPDX-FileCopyrightText: 2026 The Sanket contributors (Team Winging It)
SPDX-License-Identifier: MIT
-->
# Final research paper

The deliverable is [`Explainable AI for District-Level Prediction of Medium-Range Weather Forecast Busts over India.pdf`](Explainable%20AI%20for%20District-Level%20Prediction%20of%20Medium-Range%20Weather%20Forecast%20Busts%20over%20India.pdf). It follows the section requirements of `Research_paper/Reference/Research Paper Template.pdf` while using an IEEE-style two-column layout, Times typography, numbered IEEE citations, numbered tables/figures, declarations and a reproducibility appendix.

## Source and rebuild

`build_research_paper.py` contains the manuscript text and draws all tables/figures as vector graphics; no external image files are required.

```bash
python -m venv .venv
.venv/bin/python -m pip install reportlab pymupdf
.venv/bin/python Research_paper/Final/build_research_paper.py --check
```

The `--check` option compares the finished PDF with the template, earlier reports in `Research_paper/Final`, reference PDFs, README, documentation and survey scripts. It reports contiguous 8-word and 12-word overlap with that source corpus. This is a reproducible local similarity check, not a vendor plagiarism-service score.

## Validation output from the committed build

```text
Abstract: 228 words; keywords: 5
References: 26; all cited in text
Tables and figures: numbered and referenced in text
Template placeholders: none
Wrote Research_paper/Final/Explainable AI for District-Level Prediction of Medium-Range Weather Forecast Busts over India.pdf (36,801 bytes, 6 pages)
Local 8-word overlap, main text: 0.354%
Local 8-word overlap, final PDF: 1.885%
Local 12-word overlap, main text: 0.079%
```

The manuscript was written anew from the measured project facts. Factual values, proper names and cited reference titles are retained; prose, structure, captions and figures are original.

## Condensed Data Science AAT dataset report

[`dataset_report_DS_AAT.pdf`](dataset_report_DS_AAT.pdf) is the three-page edition of `Dataset report - Sanket.pdf`:

1. **Cover:** department letterhead and name, paper title, both students and USNs, date, and the required Data Science `22AI51` AAT statement.
2. **Dataset and preprocessing:** sources, canonical schema, variables, area-weighting and missing-data formulas, processing flow, lead-coverage heatmap, cleaning rules and chronological split.
3. **Statistical analysis:** ensemble/bias/error/label equations, error summary, four lead-day plots, tail-quantile and cleaning-effect visualisations, findings and limitations.

The report preserves the source report's **no-imputation policy**: the median-fill expression is shown explicitly as rejected, and missing weather values remain absent rather than becoming fabricated observations.

`build_dataset_report_ds_aat.py` draws the tables and five figures as vector graphics and reuses the two institutional marks from the source cover. It needs ReportLab, PyMuPDF and DejaVu fonts.

```bash
python Research_paper/Final/build_dataset_report_ds_aat.py
python Research_paper/Final/build_dataset_report_ds_aat.py --check
```

The `--check` command verifies exactly three A4 pages, the PDF title metadata, every required cover field, expected formulas and figures, text bounds, and that the condensed PDF is smaller than the source report.
