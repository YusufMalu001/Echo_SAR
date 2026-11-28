# Milestone M4 Report — Flood & Change Detection Algorithms

**Date**: 2026-11-28  
**Milestone**: M4

---

## 1. What Was Built

- **Operators & Thresholders** ([thresholding.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/detect/thresholding.py)):
  - `pixel_diff_db`, `intensity_ratio`, `log_ratio`, `otsu_threshold`, `kittler_illingworth_threshold`, `hsba_threshold` (Chini-style quadtree split + Ashman's $D \ge 2.0$ + KI), and `distribution_fit_threshold` (1D 2-component EM intersection).
- **11 `ChangeDetector` Algorithms** ([detectors.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/detect/detectors.py)):
  1. `static_db` (E1 fixed threshold baseline)
  2. `otsu` (post-event Otsu)
  3. `kittler_illingworth` (post-event minimum-error KI)
  4. `hsba` (E4 hierarchical split-based adaptive)
  5. `dist_fit` (M3 EM Gaussian-fit threshold)
  6. `log_ratio_otsu` (bi-temporal log-ratio + Otsu)
  7. `log_ratio_ki` (bi-temporal log-ratio + KI)
  8. `gamma_glrt_cfar` (Gamma Likelihood Ratio Test with $\chi^2_1$ CFAR `pfa` threshold)
  9. `gmm_mrf` (2-component diagonal GMM + ICM Markov Random Field spatial smoothing)
  10. `timeseries_z` (robust median/MAD $z$-score anomaly)
  11. `timeseries_student_t` (E3 Student-$t$ likelihood anomaly)
- **Post-Processing** ([postprocess.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/detect/postprocess.py)):
  - Morphological opening/closing, hole filling, Minimum Mapping Unit (MMU) connected-component filtering, component statistics, and switchable HAND/slope/shadow/JRC-permanent-water exclusion masks.
- **Runner, Sweep, & CLI** ([runner.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/detect/runner.py), [cli.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/cli.py)):
  - `echo-sar detect run` (YAML config or CLI args -> `ChangeResult` JSON + mask/score/confidence COGs) and `echo-sar detect sweep` (multi-method sweep + side-by-side PNG).

## 2. How to Run

```bash
.venv/bin/echo-sar detect run data/raw/India_demo/India_1050276_S1Hand.tif \
  --out-dir data/processed/m4_run --method hsba

.venv/bin/echo-sar detect sweep data/raw/India_demo/India_1050276_S1Hand.tif \
  --out-dir data/processed/m4_sweep \
  --label-path data/raw/India_demo/India_1050276_LabelHand.tif
```

## 3. Results (`India_demo` / `India_1050276`, 11 Methods)

| Method | Flooded Area (km²) | Runtime (s) | Components |
|---|---|---|---|
| `static_db` | 3.3040 | 0.1435 | 284 |
| `otsu` | 6.0965 | 0.1179 | 339 |
| `kittler_illingworth` | 0.1135 | 0.1180 | 64 |
| `hsba` | 0.1135 | 0.1418 | 64 |
| `dist_fit` | 8.0090 | 0.1217 | 350 |
| `log_ratio_otsu` | 5.5538 | 0.1171 | 343 |
| `log_ratio_ki` | 0.0412 | 0.1123 | 29 |
| `gamma_glrt_cfar` | 0.3124 | 0.1189 | 107 |
| `gmm_mrf` | 9.1902 | 0.8025 | 374 |
| `timeseries_z` | 9.9637 | 0.1487 | 410 |
| `timeseries_student_t` | 4.9608 | 0.2159 | 371 |

- **Side-by-Side Comparison Maps**:
  - [m4_india_comparison.png](file:///home/yusuf/Desktop/Echo_SAR/docs/results/figures/m4_india_comparison.png)
  - [m4_ghana_comparison.png](file:///home/yusuf/Desktop/Echo_SAR/docs/results/figures/m4_ghana_comparison.png)
- **Tests & CI**: `44 passed` (all 11 detectors recover synthetic floods with `IoU >= 0.70`, monotonic IoU improvement as speckle looks rise `1.5 -> 20.0`, deterministic outputs, `512x512` HSBA `<2.0s` CPU benchmark), `ruff` and strict `mypy` passed.

## 4. Known Limitations & Open Risks

- Notice on `India_1050276`, raw Kittler-Illingworth / HSBA without region-growing under-segments (`0.1135 km²`) because the global water/land class overlap shifts the minimum-error variance term leftward; full accuracy benchmarking across all Sen1Floods11 events (E1–E14) and failure-case audits are scheduled in M5.
- Bi-temporal and time-series demo sweeps used a synthetic pre-flood baseline anchored at the chip's 70th-percentile land backscatter because Sen1Floods11 ships single-date `S1Hand` chips.
