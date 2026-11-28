# Milestone M6 Report — Differentiating Research Experiments

**Date**: 2026-11-28  
**Milestone**: M6

---

## 1. What Was Built

- **CPU-Feasible PyTorch U-Net (E12)** ([unet.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m6/unet.py)): `SmallFloodUNet` (2-level encoder-decoder, 16 base channels, `Dropout2d(0.2)` for MC-Dropout) with LOEO training & full-resolution MC evaluation.
- **Uncertainty Calibration & Ensemble Agreement (E11)** ([uncertainty.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m6/uncertainty.py)): ECE, Brier score, reliability diagram binning, split-conformal calibration & coverage/excess-area evaluation, and 4-detector consensus agreement.
- **Differentiating Experiments (E3b, E5, E7, E8, E9, E13)** ([experiments.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m6/experiments.py), [runner.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m6/runner.py), [configs/m6_research.yaml](file:///home/yusuf/Desktop/Echo_SAR/configs/m6_research.yaml)):
  - Re-runnable via `.venv/bin/echo-sar research run --config configs/m6_research.yaml`, generating [docs/results/M6_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M6_RESULTS.md), `docs/results/m6_summary.json`, and 4 publication figures.

## 2. Key Results & Answers to RQ3, RQ5, RQ6, RQ7

- **RQ3 (E3b Preprocessing)**: `core_sigma0` (`0.4473 [0.1541, 0.7405]`), `hyp3_gamma0_rtc` (`0.4536 [0.1556, 0.7515]`), `snap_gamma0_rtc` (`0.4473`) show negligible IoU difference on flat chips because adaptive thresholding absorbs uniform radiometric offsets.
- **RQ4 (E5 Terrain)**: `hand_le_5m` achieves `+7.14%` FP reduction (`IoU = 0.4607`) with `5.10%` recall loss; `hand_le_15m` achieves `+6.50%` FP reduction (`IoU = 0.4596`).
- **RQ5 (E8 Generalization)**: Classical LOEO (`Bolivia_demo`) reaches `IoU = 0.8425`; `India_OOD_WEAK` (flagged `WEAK`) reaches `IoU = 0.8379`.
- **Optical vs. SAR (E9)**: Sentinel-2 NDWI drops below SAR (`0.4473`) at **`40.0%` cloud cover** (`0.3974`), falling to `0.1535` at `80%` cloud cover.
- **RQ6 (E11 Uncertainty)**: Split conformal (`alpha=0.10`) guarantees `0.900` coverage in-distribution, but degrades to `0.6124` under OOD shift (`Bolivia_demo`, `+232.20%` excess area). Detector ensemble agreement predicts correctness (`95.59%` accuracy when unanimous vs. `46.13%` when split).
- **RQ7 (E12 Classical vs. U-Net)**: On 4-event CPU training (`2.823s`), `SmallFloodUNet` gets `0.1241` IoU on `Bolivia_demo` vs. `0.8425` for classical `kittler_illingworth + gamma_map`.

## 3. Verification

- `52 passed` across all test suites (`test_m6_research.py` + M1–M5), `ruff check .`, `ruff format --check .`, and strict `mypy` on `echo_sar_core` + `echo_sar_analysis` all passed.
