# Milestone M2 Report — Calibrated, Terrain-Corrected, Analysis-Ready SAR

**Date**: 2026-11-28  
**Milestone**: M2

---

## 1. What Was Built

- **Interchangeable Preprocessing Backends** ([preprocess.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/preprocess.py)):
  - Unified `Preprocessor` ABC emitting `ProcessedScene` and 6-band deflated/tiled GeoTIFF COGs (`VV_linear`, `VH_linear`, `VV_db`, `VH_db`, `incidence_angle`, `valid_mask`).
  - **Backend A (`HyP3RTCPreprocessor`)**: Verified `hyp3_sdk 7.7.8` RTC options (`radiometry='gamma0'`, `resolution=10`, `scale='power'`, `dem_name='copernicus'`, `include_inc_map=True`) with local GeoTIFF caching.
  - **Backend B (`SNAPGPTPreprocessor`)**: Generates SNAP GPT XML graphs (`Apply-Orbit-File -> ThermalNoiseRemoval -> Calibration -> Terrain-Flattening -> Terrain-Correction -> LinearToFromdB -> Write`); checks `gpt` availability and skips with a clear `EchoSarError` when SNAP is not installed.
  - **Backend C (`FromScratchNumpyPreprocessor`)**: Explicit NumPy pipeline (`dB <-> linear`, clipping, speckle filtering, valid-mask) for already-calibrated GRD chips (Sen1Floods11).
- **Linear-Domain Speckle Filter Library** ([speckle.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/speckle.py)):
  - Vectorized linear-domain implementations of `boxcar`, `median`, `lee`, `refined_lee` (4-orientation directional half-planes), `gamma_map`, `frost`, `nlm` (Non-Local Means), and `multitemporal_filter` (Quegan & Yu 2001).
  - Quality & synthetic utilities: `estimate_enl`, `edge_preservation_index`, `generate_synthetic_speckle` (Gamma-distributed multiplicative noise).
- **Auxiliary Mask Layers** ([masks.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/masks.py)):
  - `compute_slope_mask`, `compute_shadow_layover_mask`, `compute_hand_mask` (D8 steepest-descent flow accumulation + downstream drainage tracing), and `compute_jrc_permanent_water_mask` — each returning a `MaskLayer` with boolean raster and provenance dictionary.
- **QA & E3b Backend Parity** ([qa.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/qa.py), [cli.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/cli.py)):
  - `echo-sar preprocess run|qc|compare-backends` emitting per-scene JSON + PNG QC reports and E3b parity statistics.

## 2. How to Run

```bash
.venv/bin/echo-sar preprocess run data/raw/India_demo/India_1050276_S1Hand.tif \
  --output-dir data/processed/m2_demo --backend numpy --speckle-filter refined_lee --window-size 5

.venv/bin/echo-sar preprocess qc \
  data/processed/m2_demo/India_1050276_S1Hand_processed_core_sigma0.tif \
  --out-dir data/processed/m2_demo/qc --raw-s1-path data/raw/India_demo/India_1050276_S1Hand.tif

.venv/bin/echo-sar preprocess compare-backends \
  data/processed/m2_demo/India_1050276_S1Hand_processed_core_sigma0.tif \
  data/processed/m2_demo/India_1050276_S1Hand_processed_hyp3_rtc.tif \
  --out-json data/processed/m2_demo/e3b_india_1050276.json \
  --label-a core_sigma0_refined_lee --label-b hyp3_rtc_lee
```

## 3. Results

- **India_1050276 QC (`core_sigma0` + `refined_lee` 5x5)**:
  - `nodata_pct`: `0.0%`, `border_noise_vh_lt_m30db_pct`: `0.093%`, `enl_before_vh`: `0.943` -> `enl_after_vh`: `1.289` (`enl_after_vv`: `1.771`), `vv_db_mean`: `-9.914 dB`, `vh_db_mean`: `-16.948 dB`, `geolocation_sanity_ok`: `true`.
- **E3b Parity (`core_sigma0_refined_lee` vs. cached `hyp3_rtc_lee` on `India_1050276`)**:
  - `n_valid_pixels`: `262144`, `mean_diff_db`: `-0.42137 dB`, `rmse_db`: `0.9943 dB`, `max_abs_diff_db`: `7.86638 dB`, `pearson_r`: `0.964868`, `js_divergence_bits`: `0.003563`.
- **Tests & CI**:
  - `26 passed` (synthetic speckle variance/ENL/edge-preservation tests, mask tests, backend tests, QA/E3b & CLI tests).
  - Coverage on `echo_sar_core`: `89.53%` (`>=85%`).
  - `ruff check .`, `ruff format --check .`, and `mypy packages/echo_sar_core/src` (strict) all passed.

## 4. Known Limitations & Open Risks

- ESA SNAP `gpt` is not installed on the local host; Backend B generates valid GPT XML graphs and skips execution cleanly with `EchoSarError` until run inside a SNAP-enabled container.
- On-demand HyP3 job submission requires NASA Earthdata credentials in `.env`; offline/demo verification uses the cached GeoTIFF path through `HyP3RTCPreprocessor`.
