# Milestone M10 Report — Make the Foundation Trustworthy

**Date**: 2026-11-29  
**Tag**: `m10-complete`  
**Compute Tier**: Tier A (CPU laptop)

---

## Deliverables Completed

1. **Part A — `Pakistan_demo` Root-Cause Diagnosis ([PAKISTAN_FAILURE.md](file:///home/yusuf/Desktop/Echo_SAR/docs/diagnostics/PAKISTAN_FAILURE.md))**:
   - Diagnosed `Pakistan_43105` across all 6 steps: `271/261,675` positive pixels (`0.1036% < 0.5%`), `0.00%` FP overlap with `JRCWaterHand`, `+0.0010` max registration shift IoU gain (`±20 px`), verified `{-1, 0, 1}` label handling, `0-day` S1/S2 acquisition gap, and cached Copernicus DEM GLO-30 (`198.6–208.8 m`, `0.00%` slope > 15°).
   - Added `MissingTerrainLayerError` (`echo_sar_core.errors`) and `require_terrain_layers` guard in `loeo.py` + regression test in `tests/test_m10_v2_foundation.py`.
2. **Part B — v2 Metric Policy ([METRIC_POLICY_v2.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/METRIC_POLICY_v2.md))**:
   - Pooled event-level IoU/F1 as primary metric; chip-level IoU gated at `>= 0.5%` positive area; near-empty chips report `false_alarm_area_km2`; Boundary F1 at `1, 2, 3, 5 px`.
   - Archived v1 tables to `docs/results/archive/` with documented reason.
3. **Part C — Data Scale ([LABEL_DEFINITIONS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/data/LABEL_DEFINITIONS.md), [SOURCES.md](file:///home/yusuf/Desktop/Echo_SAR/docs/SOURCES.md))**:
   - Ingested and manifested all **446** Sen1Floods11 hand-labeled chips across **11** events (with cached Copernicus DEM GLO-30 & `JRCWaterHand`), **40** training-only weak-label chips (`seed=42`), **24** Kuro Siwo OOD chips (`seed=42`), and **5** UrbanSARFloods OOD 512×512 windows across `20210727_Weihui` and `20230609_NovaKakhovka` (`seed=42`).
4. **Part D & E — Statistics v2 & Label-Noise Ceiling ([M10_v2_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M10_v2_RESULTS.md))**:
   - Implemented event-level bootstrap, variogram-justified spatial block bootstrap (`range = 30 px`), random-intercept LMM (`ICC = 0.7766`), Holm-Wilcoxon, Bayesian signed-rank, power analysis (`45–86` events for $\Delta\text{IoU}=0.05$), and dilation/erosion oracle ceiling (`0.8194` at `±1 px`).
   - Full-scale finding: `static_db+none` (`0.5021`) beats all adaptive thresholders (`0.2313–0.3521`, `p_holm < 0.01`) on full 11-event Sen1Floods11 because `24.9%` of chips are near-empty.
