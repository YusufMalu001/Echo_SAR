# Milestone M14 Report — Conformal Under Shift, CRC, Selective Prediction, & Active Learning

**Date**: 2026-11-29  
**Tag**: `m14-complete`  
**Compute Tier**: Tier A (CPU laptop)

---

## Deliverables Completed

1. **Conformal, Shift-Robust, & Selective Methods** ([conformal_v2.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m14/conformal_v2.py), [test_m14_conformal.py](file:///home/yusuf/Desktop/Echo_SAR/tests/test_m14_conformal.py)):
   - Implemented Split, Mondrian, Weighted CP (Tibshirani et al. 2019), Adaptive Conformal Inference (Gibbs & Candès 2021), Conformal Risk Control (Angelopoulos et al. 2024), $K$-shot event recalibration, Selective Prediction AURC, and Active Learning budget simulation.
2. **Experiments E28–E31** ([experiments.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m14/experiments.py), [M14_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M14_RESULTS.md)):
   - **E28**: $K=2$ chip target-event recalibration achieves `0.9102 [0.8786, 0.9385]` across 11 LOEO events; Weighted CP achieves `0.8987` on Sen1Floods11 and `0.9323` on Kuro Siwo OOD (vs `0.8768` Split), but drops to `0.8112` on UrbanSARFloods under concept shift.
   - **E29**: CRC achieves `0.8974` mean unseen-event recall (`0.90` target) with a `54.55%` (6/11) per-event violation rate.
   - **E30**: `ensemble_disagreement` achieves lowest AURC (`0.1019` vs `0.1335` for entropy/set size).
   - **E31**: Active learning outperforms random at $K=5, 10, 20$ (`+0.0308`, `+0.0646`, `+0.1086` IoU), after a `-0.0897` cold-start dip at $K=1$.
