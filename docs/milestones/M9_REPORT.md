# Milestone M9 Report — Maritime Ship CFAR, ONNX Edge, & Cross-Application Extension

**Date**: 2026-11-28  
**Milestone**: M9

---

## 1. What Was Built

- **Maritime Ship Detection (`echo_sar_core.maritime`)**:
  - [cfar.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/maritime/cfar.py): Land masking, `ca_cfar`, `two_param_cfar` (Gamma & K-distribution clutter tails), `cluster_ship_detections`, and deterministic `generate_synthetic_maritime_scene`.
  - [learned.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/maritime/learned.py): `TinyShipDetectorNet` (PyTorch) + ONNX FP32 export & INT8 dynamic quantization (`onnxruntime`).
  - Verified SSDD (`Apache-2.0`), HRSID (`CC BY 4.0`), and xView3-SAR licenses/DOIs in [docs/SOURCES.md](file:///home/yusuf/Desktop/Echo_SAR/docs/SOURCES.md) and [DATA_LICENSES.md](file:///home/yusuf/Desktop/Echo_SAR/DATA_LICENSES.md).
- **Cross-Application Change Detection**:
  - [cross_app.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/detect/cross_app.py): Reuses M4 `log_ratio_otsu`, `gamma_glrt_cfar`, `gmm_mrf`, and `postprocess_flood_mask` on a `SYNTHETIC` burn-scar canopy-loss scenario.
- **Feature-Flagged API & Workbench**:
  - `/maritime/detect` (`ECHO_SAR_FEATURE_MARITIME`) and `/cross-app/detect` (`ECHO_SAR_FEATURE_CROSS_APP`) in [main.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_api/src/echo_sar_api/main.py) + UI controls in [EchoSarWorkbench.tsx](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_web/src/components/EchoSarWorkbench.tsx).

## 2. Key Results (`SYNTHETIC` — [M9_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M9_RESULTS.md))

- **Maritime (`5` test scenes, 95% Bootstrap CI)**: `two_param_cfar_kdist` achieves `F1 = 0.4838 [0.4658, 0.5017]` (`Prec=0.519`, `Rec=0.4539`) vs. `ca_cfar` (`F1 = 0.3203 [0.3161, 0.3258]`) and `tiny_ship_net` (`F1 = 0.2091 [0.1117, 0.3266]`).
- **ONNX Edge (`onnxruntime` CPU)**: `onnx_fp32` (`1.61 KB`, `5.36 ms`, `F1 = 0.0508`) vs. `onnx_int8` (`6.29 KB`, `39.05 ms`, `F1 = 0.0508`).
- **Cross-App Burn-Scar**: `gmm_mrf` `IoU = 0.9358`, `log_ratio_otsu` `IoU = 0.8745`.
- **Tests & CI**: `62 passed`, `ruff`, strict `mypy` (`47` files), and `next build` all passed.
