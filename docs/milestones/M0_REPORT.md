# Milestone M0 Report — Research, Scope, Architecture, & Evaluation Plan

**Date**: 2026-11-28  
**Milestone**: M0 (Documents & Architecture only — no algorithm code)

---

## 1. What Was Built

- **Literature Map** ([docs/research/LITERATURE.md](file:///home/yusuf/Desktop/Echo_SAR/docs/research/LITERATURE.md)): 31 verified references (`[L01]`–`[L31]`) with DOIs/URLs covering SAR thresholding & hierarchical split-based methods (Otsu, Kittler-Illingworth, Martinis, Twele, Chini HSBA, Bazi, Giustarini, GFM), speckle filtering (Lee, Refined Lee, Frost, Kuan, Gamma-MAP, NLM, Quegan-Yu), HAND terrain exclusion, Sen1Floods11 / WorldFloods / Kuro Siwo, RTC (Small 2011) & SAR-optical fusion, Conformal Risk Control, Boundary IoU, and Sentinel-1 ship CFAR.
- **Research Questions** ([docs/research/QUESTIONS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/research/QUESTIONS.md)): `RQ1`–`RQ7` with explicit hypotheses, primary/secondary metrics, and expected failure modes.
- **Experiment Plan** ([experiments/PLAN.md](file:///home/yusuf/Desktop/Echo_SAR/experiments/PLAN.md)): `E1`–`E14` with YAML-driven design, pixel/boundary/area metrics, scene-level bootstrap 95% CI ($B=2000$), paired Wilcoxon signed-rank tests, LOEO cross-validation, and quantitative decision rules.
- **System Architecture** ([docs/architecture/ARCHITECTURE.md](file:///home/yusuf/Desktop/Echo_SAR/docs/architecture/ARCHITECTURE.md)): Mermaid diagrams for data flow, package boundaries, and job state machine; Pydantic v2 data contracts (`SceneManifest`, `ProcessedScene`, `ChangeResult`, `ValidationReport`); COG + Zarr + Parquet storage layout; FastAPI surface.
- **Data Plan** ([docs/data/DATA_PLAN.md](file:///home/yusuf/Desktop/Echo_SAR/docs/data/DATA_PLAN.md)): Verified endpoints for Sen1Floods11, CDSE STAC, ASF Search/HyP3, Copernicus DEM GLO-30, and JRC GSW, plus 5 demo flood events across climates (India-Assam, Pakistan-Sindh, Bolivia-Beni, Ghana-Northern, Spain-Segura) with 15 live-verified Sentinel-1/2 scene IDs.
- **Risk Register** ([docs/RISK_REGISTER.md](file:///home/yusuf/Desktop/Echo_SAR/docs/RISK_REGISTER.md)), **Sources** ([docs/SOURCES.md](file:///home/yusuf/Desktop/Echo_SAR/docs/SOURCES.md)), and **Data Licenses** ([DATA_LICENSES.md](file:///home/yusuf/Desktop/Echo_SAR/DATA_LICENSES.md)).

## 2. How to Verify

```bash
ruff check .
ruff format --check .
.venv/bin/mypy packages/echo_sar_core/src
.venv/bin/python -m pytest
npm --prefix packages/echo_sar_web run build
```

## 3. Results & Verification Summary

- All external endpoints (`stac.dataspace.copernicus.eu`, `earth-search.aws.element84.com`, `api.daac.asf.alaska.edu`, `hyp3-api.asf.alaska.edu`, `github.com/cloudtostreet/Sen1Floods11`) returned HTTP `200` during M0 verification.
- CI checks (`ruff`, `mypy` strict, `pytest` with `92.31%` coverage on `echo_sar_core`, web build) remain green.

## 4. Known Limitations & Open Risks

- Exact numeric benchmark scores from closed-access full-text papers that were not opened in full are explicitly marked `UNVERIFIED` in `LITERATURE.md` per Operating Rule 2.
- No algorithm code or data downloads were executed in M0 (by design); data manifest caching and synthetic fallback implementation begin in M1.
- Open risks `R1`–`R7` are tracked in [docs/RISK_REGISTER.md](file:///home/yusuf/Desktop/Echo_SAR/docs/RISK_REGISTER.md).
