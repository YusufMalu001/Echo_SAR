# Milestone M5 Report — Validation Engine & First Real Experiments

**Date**: 2026-11-28  
**Milestone**: M5

---

## 1. What Was Built

- **Metrics Engine** ([metrics.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/validation/metrics.py)):
  - Precision, recall, F1, IoU, Cohen's $\kappa$, overall accuracy, omission/commission error, morphological Boundary F1 (2-px tolerance), flooded-area error %, and symmetric mean Euclidean boundary distance (pixels), with explicit ignore-label handling (`-1` in Sen1Floods11 `LabelHand`).
- **Scene-Level Statistical Engine** ([stats.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/validation/stats.py)):
  - Scene-level bootstrap 95% CI ($B=2000$), two-sided paired Wilcoxon signed-rank test with rank-biserial correlation effect size, and Holm-Bonferroni multiple-comparison adjustment.
- **Error Analysis & Atlases** ([errors.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/validation/errors.py)):
  - Stratified FP/FN counts across backscatter regimes, slope, HAND, incidence angle, and distance to permanent water, plus top-$k$ worst-chip error atlas PNGs (`TP=Green, FP=Red, FN=Blue`).
- **LOEO & Experiment Runner** ([loeo.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/validation/loeo.py), [runner.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/validation/runner.py), [cli.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/cli.py)):
  - `echo-sar validate run` executing E1, E2, E4, E5-mask, E6, and LOEO (`Bolivia_demo` held out) -> deterministic `docs/results/m5_results.parquet` and [docs/results/M5_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M5_RESULTS.md).

## 2. How to Run

```bash
.venv/bin/echo-sar validate run
```

## 3. Results & Verification

- **Summary Findings** (full tables & CIs in [M5_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M5_RESULTS.md)):
  - **RQ1 (Speckle)**: On `otsu`, `gamma_map` (`IoU = 0.461 [0.183, 0.738]`, `Boundary F1 = 0.434`) and `refined_lee` (`IoU = 0.447 [0.154, 0.740]`, `Boundary F1 = 0.430`) outperform unfiltered `none` (`IoU = 0.367 [0.124, 0.641]`, `Boundary F1 = 0.332`).
  - **RQ2 (Adaptive vs. Static)**: `hsba + refined_lee` and `kittler_illingworth + refined_lee` reach `IoU = 0.512 [0.218, 0.775]` (`F1 = 0.607`) vs. `static_db` (`IoU = 0.423 [0.165, 0.688]`).
  - **LOEO (`Bolivia_demo` held out)**: Zero-leakage tuning selects `kittler_illingworth + gamma_map` (`train_mean_iou = 0.4352`), achieving `IoU = 0.8425`, `F1 = 0.9145`, `Boundary F1 = 0.5396` on `Bolivia_demo`.
  - **Failure Analysis**: Top-3 worst error atlas saved at [m5_error_atlas_top3.png](file:///home/yusuf/Desktop/Echo_SAR/docs/results/figures/m5_error_atlas_top3.png); sparse-flood chips (e.g., `Pakistan_43105` with 271 water pixels) inflate relative % area error when dark arid soil triggers false positives.
- **Tests & CI**:
  - `49 passed`, including toy confusion-matrix verification, `scikit-learn` parity, LOEO leakage-guard test, and byte-identical Parquet regeneration.
  - `ruff check .`, `ruff format --check .`, and strict `mypy` on `echo_sar_core` + `echo_sar_analysis` all passed.

## 4. Known Limitations & Open Risks

- With $N=5$ demo scenes, paired Wilcoxon tests lack statistical power ($p \ge 0.4375$); scaling to the full Sen1Floods11 hand-labeled split (446 chips) in M6/follow-on runs will tighten CIs.
- `E5_mask` in M5 used a backscatter-proxy exclusion mask (`VH <= -10 dB`); full DEM-derived HAND & JRC GSW rasters will be integrated per-chip in M6.
