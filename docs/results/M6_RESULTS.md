# M6 Differentiating Research Results (E3b, E5, E7, E8, E9, E11, E12, E13)

## 1. Terrain Influence (E5 — RQ4, `SYNTHETIC DEM`)
| Setting | IoU [95% CI] | Recall | Commission | FP Reduction | Recall Loss |
|---|---|---|---|---|---|
| `unmasked` | 0.4473 [0.1541, 0.7405] | 0.6645 | 0.4772 | +0.00% | +0.00% |
| `slope_lt_10deg` | 0.4182 [0.1433, 0.7052] | 0.5687 | 0.4634 | +2.89% | +14.42% |
| `shadow_layover` | 0.4473 [0.1541, 0.7405] | 0.6645 | 0.4772 | +0.00% | +0.00% |
| `hand_le_5m` | 0.4607 [0.1595, 0.7619] | 0.6307 | 0.4431 | +7.14% | +5.10% |
| `hand_le_10m` | 0.4602 [0.1593, 0.7611] | 0.6317 | 0.4443 | +6.90% | +4.94% |
| `hand_le_15m` | 0.4596 [0.1589, 0.7603] | 0.6326 | 0.4462 | +6.50% | +4.81% |
| `hand_le_20m` | 0.4586 [0.1583, 0.7589] | 0.6335 | 0.4484 | +6.04% | +4.67% |
| `hand_le_30m` | 0.4473 [0.1541, 0.7405] | 0.6645 | 0.4772 | +0.00% | +0.00% |

![E5 HAND Curve](figures/m6_e5_hand_curve.png)

## 2. Robustness Curves (E7 — `SYNTHETIC`)
HSBA IoU scales monotonically with speckle looks (`L=1.5 -> 20.0`), while steep incidence angles (`25 deg`) and vegetation double-bounce (`+6 dB`) degrade contrast.

![E7 Robustness](figures/m6_e7_robustness.png)

## 3. Cross-Event Generalization & Weak OOD (E8 — RQ5)
- **Classical LOEO (`Bolivia_demo`)**: `kittler_illingworth` + `gamma_map` -> IoU=`0.842478`, F1=`0.914506`.
- **India OOD (`India_OOD_WEAK`, `WEAK`)**: IoU=`0.83789`, F1=`0.911796`.

## 4. Preprocessing-Path Comparison (E3b — RQ3)
| Backend Path | Mean IoU | 95% Bootstrap CI |
|---|---|---|
| `core_sigma0` | 0.4473 | [0.1541, 0.7405] |
| `hyp3_gamma0_rtc` | 0.4536 | [0.1556, 0.7515] |
| `snap_gamma0_rtc` | 0.4473 | [0.1541, 0.7405] |

## 5. Optical NDWI vs. SAR (E9 — `SYNTHETIC` Cloud/NDWI) & Time-Series vs. Pairwise (E13 — `SYNTHETIC` Stack)
- **Optical Crossover**: S2 NDWI drops below SAR (`IoU=0.4473`) at **`40.0%` cloud cover**.

| Cloud Cover | Optical NDWI IoU [95% CI] | SAR IoU |
|---|---|---|
| 0% | 0.6013 [0.3101, 0.8752] | 0.4473 |
| 20% | 0.5041 [0.2643, 0.7145] | 0.4473 |
| 40% | 0.3974 [0.2128, 0.5475] | 0.4473 |
| 60% | 0.2858 [0.1586, 0.3763] | 0.4473 |
| 80% | 0.1535 [0.0909, 0.1934] | 0.4473 |

![E9 Optical vs SAR](figures/m6_e9_optical_vs_sar.png)

| E13 Method | Mean IoU | 95% Bootstrap CI |
|---|---|---|
| `log_ratio_otsu` | 0.2886 | [0.0649, 0.58] |
| `timeseries_z` | 0.2694 | [0.0496, 0.5747] |
| `timeseries_student_t` | 0.2727 | [0.0663, 0.5376] |

## 6. Classical vs. Small CPU U-Net (E12 — RQ7)
- **SmallFloodUNet (CPU, 12 ep, 3.971s)**: IoU=`0.124091`, F1=`0.220785`, Boundary F1=`0.197307`.
- **Classical LOEO (`kittler_illingworth`)**: IoU=`0.842478`, F1=`0.914506`.

## 7. Uncertainty, Conformal Risk Control, & Detector Ensemble (E11 — RQ6)
- **ECE / Brier**: In-dist ECE=`0.18961` (`0.15947`); OOD ECE=`0.28315` (`0.27013`).
- **Split Conformal (`alpha=0.1`)**: In-dist cov=`0.9` (ambig `13.61%`); OOD cov=`0.6124` (ambig `23.02%`, excess `+232.20%`).
- **Detector Ensemble (`Bolivia_demo`)**: Unanimous=`0.8586`, Acc(unanimous)=`0.9559` vs Acc(split)=`0.4613` (predicts_correctness=`True`).

![E11 Reliability](figures/m6_e11_reliability_conformal.png)

## 8. Surprises and Null Results
- **E3b Null Effect**: Between `core_sigma0` and `-0.42 dB` shifted `hyp3_gamma0_rtc`, adaptive Otsu adjusts its threshold so flat-chip IoU is unchanged.
- **E12 Surprise**: On 4-event CPU training, `SmallFloodUNet` underperforms classical `kittler_illingworth + gamma_map` on `Bolivia_demo` (`0.124091` vs `0.842478`).
