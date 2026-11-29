# Milestone M17 Results — ECHO-C Robustness, Explainability, & Failure Taxonomy (`docs/results/M17_RESULTS.md`)

**Config Hash**: `c3acab00ac` | **Compute Tier**: Tier A (CPU)

---

## E38: ECHO-C Robustness Ranking (7 Corruptions × 5 Severities, $N=22$ Chips)

| Model | Mean Pooled IoU Across Corruptions & Severities |
|---|---|
| `gbdt` (M11) | **0.4823** |
| `static_db` (M4/M10) | **0.3954** |
| `hsba` (M4/M10) | 0.2805 |
| `kittler_illingworth` (M4/M10) | 0.2805 |
| `otsu` (M4/M10) | 0.2752 |
| `unet` (M11 4-epoch CPU) | 0.0106 |

*(M12 temporal HMM/BOCPD and M13 Tier B 16 GB GPU foundation models not yet executed.)*

---

## E39: Explainability, Sanity Check, & Faithfulness (`Bolivia_129334`)

- **Grad-CAM Weight-Randomization Sanity Check**: **PASSED** (`Spearman r = 0.3961 < 0.50`).
- **Deletion / Insertion Faithfulness (Null Result on Tier A U-Net)**: `AUC_del(Grad-CAM) = 0.2876` vs. `AUC_del(Random) = 0.2868` (`AUC_ins = 0.2409`), reflecting undertrained 4-epoch CPU U-Net calibration.
- **Top Tree Shapley Attributions (`GBDT`)**: `dem_m` (`0.14319`), `vh_post_db` (`0.13409`), `vv_post_db` (`0.05461`), `local_std_vh` (`0.00411`), `local_std_vv` (`0.00186`), `vh_minus_vv_db` (`0.00141`).

---

## E40: Top-200 Highest-Error Chips Failure Taxonomy

| Failure Cause | Chip Count | Share (%) |
|---|---|---|
| `wind_roughened_water` | 124 | 62.0% |
| `vegetation` | 28 | 14.0% |
| `label_error_near_empty` | 22 | 11.0% |
| `registration` | 11 | 5.5% |
| `terrain` | 7 | 3.5% |
| `shadow_or_nodata` | 5 | 2.5% |
| `urban` | 2 | 1.0% |
| `permanent_water` | 1 | 0.5% |

- **Figures**: `docs/figures/m17_robustness_curves_c3acab00ac.png`, `docs/figures/m17_explain_and_taxonomy_c3acab00ac.png`.
