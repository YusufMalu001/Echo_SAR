# Milestone M17 Report — Stress-Test & Explain

**Date**: 2026-11-29  
**Tag**: `m17-complete`  
**Compute Tier**: Tier A (CPU laptop)

---

## Deliverables Completed

1. **ECHO-C Pip-Installable Corruption Benchmark** ([packages/echo_c/](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_c/pyproject.toml), [corruptions.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_c/src/echo_c/corruptions.py)):
   - Implemented 7 parameterized SAR corruptions (`speckle_enl`, `radiometric_offset`, `incidence_shift`, `misregistration`, `striping`, `partial_nodata`, `polarization_dropout`) across severities `1..5`, installed as `echo-c 2.0.0`, and unit-tested across all severities.
2. **E38–E40 Results** ([M17_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M17_RESULTS.md), [explain.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m17/explain.py), [experiments.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m17/experiments.py)):
   - **E38**: `gbdt` (`0.4823`) and `static_db` (`0.3954`) lead ECHO-C robustness over adaptive thresholders (`0.2752–0.2805`).
   - **E39**: Grad-CAM passes weight-randomization sanity (`r = 0.3961`), with a null deletion-AUC faithfulness result (`0.2876` vs `0.2868` random) on the 4-epoch Tier A U-Net.
   - **E40**: Classified top-200 error chips (`wind_roughened_water` 62.0%, `vegetation` 14.0%, `near_empty` 11.0%, `registration` 5.5%, `terrain` 3.5%, `shadow_nodata` 2.5%, `urban` 1.0%, `permanent_water` 0.5%).
