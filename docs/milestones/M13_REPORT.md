# Milestone M13 Report — M13-lite Fair Learned vs. Classical Comparison

**Date**: 2026-11-29  
**Tag**: `m13-lite-complete`

---

## 1. Foundation Model Verification & Decision (Rule 1)
- Verified `ibm-esa-geospatial/TerraMind-1.0-base` and `TerraMind-1.0-small` (`apache-2.0`, HuggingFace API) as the best-supported Sentinel-1 multimodal foundation models for a 16 GB T4 GPU (`Prithvi-EO-2.0-300M` is native 6-band HLS optical).
- Because this host is CPU-only (`CUDA available: False`, 4-core i7-7600U), foundation-model fine-tuning is **not usable** here; per M13-lite Rule 1, we logged the choice in [DECISIONS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/DECISIONS.md) and executed **Steps 2 & 4** (`TunedFloodUNet` vs `static_db`).

## 2. Protocol & Scope
- Pre-registered in [PLAN_v2.md](file:///home/yusuf/Desktop/Echo_SAR/experiments/PLAN_v2.md): held-out events = `Bolivia`, `India`, `Spain`; validation early-stopping event = `Ghana`; training pool = remaining 7 Sen1Floods11 events. **Full 11-event LOEO was dropped for compute.**
- Trained `TunedFloodUNet` across 3 seeds (`42, 123, 456`) and 3 label fractions (`5%, 25%, 100%`) with flips/90° rotations, `AdamW`, `CosineAnnealingLR`, and `Ghana` early stopping.

## 3. Key Findings ([M13_LITE_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M13_LITE_RESULTS.md))
- `TunedFloodUNet` (100%) reaches `0.6203 [0.5231, 0.7028]` (seed std `0.0132`) vs. `static_db` `0.5965`; Holm-corrected paired Wilcoxon yields `p_holm = 1.0` → **no reliable difference** at $N=3$ held-out events.
- Temperature scaling on `Ghana` reduces 100% U-Net ECE from `0.2767` to `0.0756` (`0.0506` at 25%).
- Exported ONNX model (`9.07 KB`) runs `512×512` CPU inference in `132.61 ms`, and updated [ECHO-Bench LEADERBOARD](file:///home/yusuf/Desktop/Echo_SAR/benchmarks/echo_bench/LEADERBOARD.md), [CLAIMS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/CLAIMS.md), and `README.md`.
