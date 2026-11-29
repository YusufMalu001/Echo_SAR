# Milestone M11 Report — Detect Floods That Thresholds Cannot See

**Date**: 2026-11-29  
**Tag**: `m11-complete`  
**Compute Tier**: Tier A (CPU laptop)

---

## Deliverables Completed

1. **Taxonomy Module & Mapping ([taxonomy.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/detect/taxonomy.py), [TAXONOMY_MAP.md](file:///home/yusuf/Desktop/Echo_SAR/docs/data/TAXONOMY_MAP.md))**:
   - Canonical 5-class taxonomy (`non_flood`, `open_flood_water`, `flooded_vegetation`, `flooded_urban`, `permanent_water`, plus `ignore = -1`) with explicit lossiness flags across Sen1Floods11, Kuro Siwo, UrbanSARFloods, and MMFlood.
2. **Increase-in-Backscatter & Coherence Modules ([bright_flood.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/detect/bright_flood.py), [coherence.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/detect/coherence.py), [worldcover.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/ingest/worldcover.py))**:
   - CFAR-gated positive `delta_vv` / `delta_vh` / `delta_vh_vv` detectors gated by ESA WorldCover 10m v200 and GHSL built-up fraction.
   - Pre/post coherence loss ($\Delta\gamma$) and documented ASF HyP3 InSAR / SNAP graph specs (Tier A fallback using UrbanSARFloods precomputed SLC coherence).
3. **Multi-Class Models & E15–E18 Suite ([multiclass.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m11/multiclass.py), [experiments.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m11/experiments.py), [M11_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M11_RESULTS.md))**:
   - E15 confirms open-water thresholding misses `31.33% [21.72%, 41.23%]` of flooded vegetation and `83.98% [70.67%, 96.01%]` of flooded urban area.
   - E16–E17 show bi-temporal `ratio_diff` improves GBDT `open_flood_water` LOEO IoU (`0.1517 -> 0.4361`), while LOEO `flooded_urban` collapses to `0.0` when the held-out fold lacks urban-flood training examples (unsupervised `bright_flood_cfar` achieves `0.0391`).
   - E18 quantifies `Built-up (50)` failure (`IoU = 0.0338`, `79.90%` omission) and `DESCENDING` (`0.6278`) vs. `ASCENDING` (`0.3235`) stratification.
