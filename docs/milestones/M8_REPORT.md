# Milestone M8 Report — Independent Validation, Documentation, & `v1.0.0` Release

**Date**: 2026-11-28  
**Milestone**: M8 (`v1.0.0`)

---

## 1. What Was Built

- **Independent Reproduction (`make reproduce`)**: [Makefile](file:///home/yusuf/Desktop/Echo_SAR/Makefile) runs demo ingestion, M3 stats, M5 validation, M6 research, byte-identical Parquet diffing, and the full pytest suite.
- **Red-Team Regression Suite**: [tests/test_m8_redteam_and_benchmarks.py](file:///home/yusuf/Desktop/Echo_SAR/tests/test_m8_redteam_and_benchmarks.py) covering mixed orbits, misaligned bboxes, wrong CRS, `99%` nodata, all-NaN tiles, and `±100 dB` outliers.
- **Runtime & Memory Benchmarks**: [scripts/benchmark_methods.py](file:///home/yusuf/Desktop/Echo_SAR/scripts/benchmark_methods.py) -> [docs/results/m8_benchmarks.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/m8_benchmarks.md).
- **Documentation & Cards**: [README.md](file:///home/yusuf/Desktop/Echo_SAR/README.md), [mkdocs.yml](file:///home/yusuf/Desktop/Echo_SAR/mkdocs.yml), [METHOD_CARDS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/cards/METHOD_CARDS.md), [DATA_CARD.md](file:///home/yusuf/Desktop/Echo_SAR/docs/cards/DATA_CARD.md), [MODEL_CARD_UNET.md](file:///home/yusuf/Desktop/Echo_SAR/docs/cards/MODEL_CARD_UNET.md), [ETHICS_AND_LIMITATIONS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/ETHICS_AND_LIMITATIONS.md).
- **Research Paper & PDF**: [docs/paper/REPORT.md](file:///home/yusuf/Desktop/Echo_SAR/docs/paper/REPORT.md) + [docs/paper/REPORT.pdf](file:///home/yusuf/Desktop/Echo_SAR/docs/paper/REPORT.pdf) built via [scripts/build_paper_pdf.py](file:///home/yusuf/Desktop/Echo_SAR/scripts/build_paper_pdf.py).
- **Release & Outreach Kit**: `1.0.0` version bump, [CHANGELOG.md](file:///home/yusuf/Desktop/Echo_SAR/CHANGELOG.md), [CITATION.cff](file:///home/yusuf/Desktop/Echo_SAR/CITATION.cff), [LINKEDIN_SERIES.md](file:///home/yusuf/Desktop/Echo_SAR/docs/outreach/LINKEDIN_SERIES.md), [RESUME_AND_SUMMARY.md](file:///home/yusuf/Desktop/Echo_SAR/docs/outreach/RESUME_AND_SUMMARY.md), [DEMO_SCRIPT.md](file:///home/yusuf/Desktop/Echo_SAR/docs/outreach/DEMO_SCRIPT.md).

## 2. Verification

- `make reproduce`: passed with byte-identical `m5_results.parquet` verification.
- `ruff check .`, `ruff format --check .`, strict `mypy` across all 3 Python packages, and `58 passed` in `pytest` all succeeded.
