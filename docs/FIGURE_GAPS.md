# Figure Source Data Gaps

Per ECHO-SAR honesty and anti-fabrication rules, any missing source data for `docs/figures/` is documented here rather than invented:

1. **`hero_flood_panel.png` (Pre-Flood VV & Log-Ratio Panels)**:
   - Sen1Floods11 ships single-date `S1Hand` chips (`Bolivia_129334_S1Hand.tif`). A real pre-flood Sentinel-1 GRD scene (`S1B_IW_GRDH_1SDV_20171130T095020_20171130T095045_008509_00F17A_C9B7_COG`) was verified on CDSE STAC in `DATA_PLAN.md` but not downloaded/co-registered locally due to CDSE OIDC credential requirements.
   - Panels 1 and 3 therefore use the deterministic `SYNTHETIC` pre-flood baseline anchored at the chip's 70th-percentile land backscatter (explicitly labeled `[SYNTHETIC Baseline]` in the figure).
2. **`error_atlas.png` (Slope / HAND Captions & Top-6 Unique Chips)**:
   - Only 5 demo chips (1 per climate event) are cached in `manifests/*.json`, so the top-6 panel shows the 6 highest-error `(event, method)` evaluations from `docs/results/m5_results.parquet`.
   - Local Copernicus DEM GLO-30 tiles (`s3://copernicus-dem-30m`) are not cached under `data/`, so slope/HAND values are marked `[DEM not cached: slope/HAND N/A]` rather than fabricated.
3. **`cloud_crossover.png` (`SIMULATED`)**:
   - Uses simulated Sentinel-2 NDWI and random cloud occlusion over the 5 demo chips from `docs/results/m6_summary.json`; explicitly titled `SIMULATED`.
