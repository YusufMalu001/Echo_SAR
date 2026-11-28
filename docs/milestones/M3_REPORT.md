# Milestone M3 Report — Signal & Statistical Analysis

**Date**: 2026-11-28  
**Milestone**: M3

---

## 1. What Was Built

- **Distribution & Polarization Statistics** ([distributions.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/stats/distributions.py)):
  - MLE Gamma, Log-Normal, and method-of-moments K-distribution fits; Hartigan dip bimodality test (exact GCM/LCM envelopes + uniform-null bootstrap); Bhattacharyya & Jeffries-Matusita separability; Cohen's $d$ with bootstrap 95% CI; incidence-angle linear regression per class.
- **Spatial Statistics** ([spatial.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/stats/spatial.py)):
  - Empirical variograms, local variance maps, GLCM texture (`contrast`, `homogeneity`, `energy`, `entropy`), and 4-neighbor rook global Moran's $I$.
- **Speckle Experiment E2 (Analysis Half)** ([speckle_eval.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/stats/speckle_eval.py)):
  - Evaluates `filter x window_size` on ENL gain, Edge Preservation Index (EPI), JM separability delta, and labeled-boundary gradient blur %.
- **Temporal Statistics Foundation** ([temporal.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/stats/temporal.py)):
  - `xarray` time-series stack builder, robust per-pixel median/MAD baselines, and OLS harmonic seasonal model + anomaly $z$-scores.
- **Publication Figures & Report Generator** ([figures.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/stats/figures.py), [report.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/stats/report.py), [cli.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/cli.py)):
  - `echo-sar analyze stats --event India_demo` generating [docs/results/M3_stats.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M3_stats.md) and config-hashed figures (`*_0640ad82.png`).

## 2. How to Run

```bash
.venv/bin/echo-sar analyze stats --event India_demo
```

## 3. Key Results (`India_demo` / `India_1050276`)

- **Polarization Separability**: `VH` is the strongest single channel (`JM = 0.5016`, Cohen's $d = -1.6103$, 95% CI `[-1.5546, -1.3678]`) vs. `VV` (`JM = 0.2911`, $d = -1.1222$) and `VH-VV` (`JM = 0.0893`).
- **Spatial Autocorrelation**: Global Moran's $I = 0.88438$ (strong spatial clustering, confirming pixel-level independence assumptions are invalid and justifying scene-level bootstrap CIs).
- **E2 Speckle Trade-off & Counter-Intuitive Finding**:
  - `boxcar 7x7` achieves `2.317x` ENL gain but collapses EPI to `0.3033` and blurs `67.23%` of labeled boundary gradients.
  - `gamma_map 5x5` (`EPI = 0.9262`, blur `31.45%`, `JM = 0.6120`) and `refined_lee 5x5` (`EPI = 0.9196`, blur `37.90%`, `JM = 0.6101`) preserve edges while improving JM separability by `+0.11`.
  - Additionally, `Hartigan dip = 0.00001` (`p = 1.0`) shows that even with `19.20%` water, global chip VH backscatter is statistically unimodal due to class overlap (`-21.34 ± 4.21 dB` vs. `-15.89 ± 3.16 dB`), motivating split-based/HSBA thresholding in M4.
- **Tests & CI**: `30 passed`, `89.60%` coverage on `echo_sar_core`, `ruff` & strict `mypy` passed on both `echo_sar_core` and `echo_sar_analysis`.

## 4. Known Limitations & Open Risks

- Sen1Floods11 `LabelHand` provides binary water/non-water labels (`0`/`1`), so multi-class landcover splits (flooded vegetation vs. urban vs. bare soil) will require auxiliary landcover masks (e.g., ESA WorldCover) in future tracks.
- Incidence-angle dependence is implemented and tested on synthetic incidence grids; Sen1Floods11 chips do not ship per-pixel incidence rasters.
