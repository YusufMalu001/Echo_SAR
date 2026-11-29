# Milestone M11 Results — Detect Floods That Thresholds Cannot See (`docs/results/M11_RESULTS.md`)

**Config Hash**: `bf6b236863` | **Compute Tier**: Tier A (CPU)  
**Datasets**:
- `44` stratified Sen1Floods11 hand-labeled chips (4/event × 11 events) paired with ESA WorldCover 10m v200 and `JRCWaterHand`.
- `5` UrbanSARFloods OOD chips (`20210727_Weihui`: 3, `20230609_NovaKakhovka`: 2) with pre/post VV/VH dB and SLC interferometric coherence.

---

## E15: Missed-Area by Open-Water Thresholding (`static_db`)

| Canonical Class | Events ($N$) | Mean Missed Fraction [95% Event CI] | Key Per-Event Missed Fractions |
|---|---|---|---|
| `open_flood_water` | 13 | 0.1460 [0.1114, 0.1834] | `Weihui`: 0.2887, `Somalia`: 0.2662, `Spain`: 0.1886 |
| `flooded_vegetation` | 11 | **0.3133 [0.2172, 0.4123]** | `Sri-Lanka`: 0.6821, `Ghana`: 0.4873, `Pakistan`: 0.4267, `India`: 0.4197 |
| `flooded_urban` | 10 | **0.8398 [0.7067, 0.9601]** | `Weihui`: 0.9926, `India`: 0.9762, `Pakistan`: 0.9375 |

**Hypothesis Check**: Confirmed for both `flooded_vegetation` (`31.33% > 20%`) and `flooded_urban` (`83.98% > 20%`).

---

## E16 & E17: Feature Ablation, Multi-Class Models, & Coherence Value (UrbanSARFloods LOEO)

| Model / Feature Set | Open Flood IoU (F1) | Flooded Urban IoU (F1) | Runtime (s) |
|---|---|---|---|
| GBDT `dB_only` | 0.1517 (0.2635) | 0.0000 (0.0000) | 2.801 |
| GBDT `dB+ratio_diff` | **0.4361 (0.6074)** | 0.0000 (0.0000) | 3.085 |
| GBDT `dB+ratio_diff+texture` | 0.3901 (0.5612) | 0.0000 (0.0000) | 2.781 |
| GBDT `dB+ratio+tex+context` | 0.3992 (0.5706) | 0.0000 (0.0000) | 3.171 |
| GBDT `all_with_coherence` | 0.3793 (0.5500) | 0.0000 (0.0000) | 3.346 |
| `MultiClassFloodUNet` (13 ch, LOEO) | 0.0000 (0.0000) | 0.0000 (0.0000) | 9.645 |
| `bright_flood_cfar` (unsupervised) | N/A | **0.0391 (0.0753)** | < 0.1 |

**Negative / Null Findings**:
- **LOEO Urban Generalization**: Because `20230609_NovaKakhovka` has 0 `flooded_urban` pixels in its sampled windows, holding out `20210727_Weihui` leaves zero urban-flood training examples, so supervised LOEO GBDT and U-Net score `0.0` on `flooded_urban`. Unsupervised `bright_flood_cfar` recovers `IoU = 0.0391` (`F1 = 0.0753`) without urban training labels.
- **E17 Coherence Cost-Benefit**: Adding SLC coherence (`coh_pre, coh_post, coh_loss`) yields $\Delta\text{IoU} = -0.0199$ on `open_flood_water` and `0.0` on `flooded_urban` in 2-event LOEO (`3.35s` vs `3.17s` GBDT; `6.5–7.4 GB/event` full SLC GeoTIFFs), though `coh_post` (`0.0091`) and `coh_pre` (`0.0060`) rank 5th and 6th in permutation importance.

---

## E18: Land-Cover & Orbit Stratification (`Sen1Floods11`, $N=44$ Chips)

| Stratum | IoU | Omission Error | Commission Error | Ref Flood Pixels |
|---|---|---|---|---|
| WorldCover `Perm. Water (80)` | 0.8860 | 0.0370 | 0.0827 | 413,467 |
| WorldCover `Wetland/Mangrove (90,95)` | 0.5845 | 0.1384 | 0.3550 | 86,892 |
| WorldCover `Shrub/Grass (20,30)` | 0.5313 | 0.1977 | 0.3886 | 580,699 |
| WorldCover `Tree cover (10)` | 0.5131 | 0.3948 | 0.2286 | 238,010 |
| WorldCover `Cropland (40)` | 0.4351 | 0.1484 | 0.5293 | 403,407 |
| WorldCover `Bare/Sparse (60)` | 0.1996 | 0.1587 | 0.7926 | 23,826 |
| WorldCover `Built-up (50)` | **0.0338** | **0.7990** | **0.9609** | 4,817 |
| Orbit `DESCENDING` | 0.6278 | 0.1448 | 0.2976 | 1,409,575 |
| Orbit `ASCENDING` | 0.3235 | 0.2926 | 0.6266 | 348,430 |

---

## Figures
- **What Thresholds Miss Atlas**: `docs/figures/m11_what_thresholds_miss_bf6b236863.png`
- **Feature Importance**: `docs/figures/m11_feature_importance_bf6b236863.png`
