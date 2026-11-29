# Milestone M13-lite Results — Fair Learned vs. Classical Comparison (`docs/results/M13_LITE_RESULTS.md`)

**Config Hash**: `f7cde9b7db` | **Compute**: Tier A CPU fallback (`CUDA available: False` on i7-7600U; `TerraMind-1.0` skipped per Rule 1)  
**Protocol**: Training events = 7 remaining Sen1Floods11 events; Validation early-stopping event = `Ghana`; Held-out test events = `Bolivia`, `India`, `Spain` (full 11-event LOEO dropped for compute).

---

## 1. Label Efficiency, Generalization Gap, & Calibration (3 Seeds: `42, 123, 456`)

| Model / Label Fraction | Held-Out Mean IoU [95% Event CI] | Seed Std | Gen Gap (Val − Test) | ECE Before → After Temp Scaling |
|---|---|---|---|---|
| `static_db` (Classical, identical postprocess) | `0.5965` (`Bol=0.7051, Ind=0.5245, Spa=0.5599`) | N/A | N/A | `0.1047` (uncalibrated) |
| `TunedFloodUNet` (5% labels) | `0.5228 [0.4417, 0.6786]` | `0.0516` | `-0.2291` | `0.3427 → 0.1448` |
| `TunedFloodUNet` (25% labels) | `0.6152 [0.5254, 0.6993]` | `0.0149` | `-0.0973` | `0.2463 → 0.0506` |
| `TunedFloodUNet` (100% labels) | `0.6203 [0.5231, 0.7028]` | `0.0132` | `-0.1486` | `0.2767 → 0.0756` |

- **Statistical Test**: Paired Wilcoxon (`TunedFloodUNet 100%` vs `static_db` across `Bolivia`, `India`, `Spain`): `p = 1.0`, `p_holm = 1.0` → **no reliable difference**.
- **ONNX Export**: `docs/results/m13_lite_unet.onnx` (`9.07 KB`), CPU `512×512` latency = **`132.61 ms`**.
- **Figure**: `docs/figures/m13_lite_learning_and_gap_f7cde9b7db.png`.
