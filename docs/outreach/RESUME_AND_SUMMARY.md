# ECHO-SAR v2.0.0 — One-Page Executive Summary

**ECHO-SAR v2.0.0** is an open-source, reproducible Sentinel-1 SAR flood mapping, benchmarking (**ECHO-Bench**), stress-testing (**ECHO-C**), and operational impact platform.

- **Trustworthy Evaluation (M10)**: Pooled event-level IoU/F1 across all `446` Sen1Floods11 hand-labeled chips (`11` events) + `Kuro Siwo` (`24` chips) and `UrbanSARFloods` (`5` windows). `static_db` (`0.5021 [0.3819, 0.6204]`) beats adaptive thresholders (`0.2313–0.3521`, `p_holm < 0.01`) because `24.9%` of chips are near-empty.
- **Beyond Open Water (M11)**: Quantifies `31.33%` missed `flooded_vegetation` and `83.98%` missed `flooded_urban` by open-water thresholds; implements 5-class taxonomy, CFAR bright-flood detectors, WorldCover/orbit stratification, and GBDT/U-Net baselines.
- **Uncertainty Under Shift (M14)**: Implements Split, Mondrian, Weighted CP, ACI, CRC, selective prediction (`AURC = 0.1019`), active learning (`+0.1086` IoU at $K=20$), and $K=2$ chip recalibration (`0.9102` coverage).
- **Consequence & Service (M15–M16)**: Hydrologic connectivity cuts FPs by `35.57%` (`0.88%` recall loss); automated PDF + GeoPackage impact reports for `India_Assam` and `India_Bihar`; fast-path replay achieves `1.32–2.12 s`/chip (`3.001 h` acq-to-map).
- **Stress-Test & Explainability (M17)**: Pip-installable `echo-c 2.0.0` (7 corruptions × 5 severities), Grad-CAM sanity checks, and top-200 failure taxonomy.
