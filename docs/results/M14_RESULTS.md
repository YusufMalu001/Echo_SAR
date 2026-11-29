# Milestone M14 Results — Conformal Under Shift, CRC, Selective Prediction, & Active Learning (`docs/results/M14_RESULTS.md`)

**Config Hash**: `a4bde883a7` | **Target $\alpha$**: `0.10` ($1 - \alpha = 0.90$) | **Compute Tier**: Tier A (CPU)

---

## E28: Coverage Under Shift (11 Sen1Floods11 LOEO Events + 2 External OOD Datasets)

| Method | Sen1Floods11 Mean Cov [95% CI] | Mean Set Size | Kuro Siwo OOD Cov (Size) | UrbanSARFloods OOD Cov (Size) |
|---|---|---|---|---|
| Split Conformal | 0.8918 [0.8377, 0.9350] | 1.2179 | 0.8768 (1.5415) | 0.9028 (1.1916) |
| Mondrian (Class-Cond.) | 0.8912 [0.8374, 0.9343] | 1.1978 | 0.8778 (1.5152) | **0.9040 (1.1760)** |
| Weighted CP (Tibshirani 2019) | 0.8987 [0.8573, 0.9338] | 1.2348 | **0.9323 (1.6892)** | 0.8112 (0.9804) |
| ACI (Gibbs & Candès 2021) | 0.8879 [0.8310, 0.9343] | 1.2050 | N/A | N/A |
| **K-Shot Event Recalibration ($K=2$ chips)** | **0.9102 [0.8786, 0.9385]** | 1.2899 | N/A | N/A |

**When Guarantees Hold, Fail, & Cheapest Fix**:
- **Hold**: Within-distribution or under pure covariate shift ($P(Y|X)$ unchanged, e.g., `Kuro Siwo`), **Weighted CP** restores coverage (`0.8768 -> 0.9323`) with **zero target labels**.
- **Fail**: Across events with concept shift $P(Y|X)$ (e.g., vegetated/urban backscatter in `Ghana`, `Pakistan`, `UrbanSARFloods`), source-calibrated Split/Weighted CP and CRC can under-cover per event.
- **Cheapest Fix**: **2-chip ($K=2$) target-event recalibration** restores coverage to `0.9102 [0.8786, 0.9385]` across unseen events.

---

## E29: Conformal Risk Control (Target Recall $\ge 0.90$, FNR $\le 0.10$)

- **Mean Unseen-Event Recall**: `0.8974` (near `0.90` target on average).
- **Per-Event Violation Rate**: **`54.55%` (6/11 events)** violated `FNR <= 0.10` (`Ghana`: `0.7964`, `Pakistan`: `0.8089`, `India`: `0.8585`, `Somalia`: `0.8706`, `Nigeria`: `0.8837`, `Sri-Lanka`: `0.8923`) because cross-event shift breaks exchangeability.

---

## E30: Selective Prediction (AURC)

| Abstention Signal | Mean AURC (11 LOEO Events) |
|---|---|
| **`ensemble_disagreement`** | **0.1019** |
| `entropy` | 0.1335 |
| `conformal_set_size` | 0.1335 |

---

## E31: Active Learning Annotation Budget ($K \in \{1, 5, 10, 20\}$ Chips)

| Budget ($K$) | Events ($N$) | Uncertainty IoU [95% CI] | Random IoU [95% CI] | $\Delta\text{IoU}$ |
|---|---|---|---|---|
| 1 | 11 | 0.3684 [0.2124, 0.5330] | **0.4581 [0.3430, 0.5785]** | `-0.0897` |
| 5 | 11 | **0.5115 [0.3900, 0.6333]** | 0.4807 [0.3699, 0.5935] | `+0.0308` |
| 10 | 11 | **0.5339 [0.4124, 0.6612]** | 0.4693 [0.3665, 0.5861] | `+0.0646` |
| 20 | 9 | **0.5431 [0.4050, 0.6801]** | 0.4345 [0.2966, 0.5863] | `+0.1086` |

---

## Figures
- `docs/figures/m14_coverage_vs_event_a4bde883a7.png`
- `docs/figures/m14_risk_coverage_and_budget_a4bde883a7.png`
