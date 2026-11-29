# Milestone M15 Report — From Extent to Consequence (India Case Study)

**Date**: 2026-11-29  
**Tag**: `m15-complete`  
**Compute Tier**: Tier A (CPU laptop)

---

## Deliverables Completed

1. **Hydrologic Plausibility & FwDET Depth** ([hydrology.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/hydrology.py)):
   - Implemented `hand_flood_prior`, `hydrologic_connectivity_filter`, and `estimate_flood_depth_fwdet` (`UNVALIDATED` model output with DEM perturbation sensitivity).
2. **Exposure, Impact Uncertainty, & Automated PDF + GeoPackage** ([impact.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m15/impact.py)):
   - Reprojects WorldPop India 1km (`18.31 MB` cached) and ESA WorldCover 10m onto chip grids, propagates ensemble min–max uncertainty, and exports OGC GeoPackage (`.gpkg`) + PDF reports per event.
3. **E32–E34 & India Case Study** ([experiments.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m15/experiments.py), [M15_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M15_RESULTS.md)):
   - **E32**: Connectivity filter reduces FPs by `35.57%` with `0.88%` mean recall loss across all 11 Sen1Floods11 events.
   - **E33–E34**: Quantified FwDET depth sensitivity (`0.183 m -> 1.666 m` under `0–5 m` DEM noise) and Assam (`STRONG`) + Bihar (`WEAK`) impact uncertainty ranges.
