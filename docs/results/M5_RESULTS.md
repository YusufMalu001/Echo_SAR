# M5 Experimental Results (E1, E2, E4, E5-mask, E6 & LOEO)

**Events**: `India_demo, Pakistan_demo, Bolivia_demo, Ghana_demo, Spain_demo` ($N=5$ scenes)
**Parquet Results Table**: `docs/results/m5_results.parquet`

## 1. Summary Table (Scene-Level Mean & 95% Bootstrap CI, $B=2000$)

| Exp | Method | Filter | Masked | IoU [95% CI] | Boundary F1 [95% CI] | F1 | Area Err (%) |
|---|---|---|---|---|---|---|---|
| E1 | `static_db` | `none` | False | 0.423 [0.165, 0.688] | 0.407 [0.152, 0.637] | 0.525 | +3893.3% |
| E2 | `otsu` | `boxcar` | False | 0.446 [0.142, 0.750] | 0.434 [0.169, 0.682] | 0.532 | +4401.4% |
| E2 | `otsu` | `gamma_map` | False | 0.461 [0.183, 0.738] | 0.434 [0.173, 0.679] | 0.557 | +3974.2% |
| E2 | `otsu` | `none` | False | 0.367 [0.124, 0.641] | 0.332 [0.081, 0.587] | 0.471 | +4204.7% |
| E2 | `otsu` | `refined_lee` | False | 0.447 [0.154, 0.740] | 0.430 [0.168, 0.681] | 0.537 | +4048.8% |
| E4 | `gmm_mrf` | `refined_lee` | False | 0.324 [0.086, 0.621] | 0.308 [0.057, 0.565] | 0.415 | +6760.5% |
| E4 | `hsba` | `refined_lee` | False | 0.512 [0.218, 0.775] | 0.440 [0.211, 0.605] | 0.607 | +1938.4% |
| E4 | `kittler_illingworth` | `refined_lee` | False | 0.512 [0.218, 0.775] | 0.440 [0.211, 0.605] | 0.607 | +1938.4% |
| E5_mask (`PROXY`) | `otsu` | `refined_lee` | True | 0.447 [0.154, 0.740] | 0.430 [0.168, 0.681] | 0.537 | +4048.8% |
| E6 (`SYNTHETIC pre`) | `gamma_glrt_cfar` | `refined_lee` | False | 0.177 [0.019, 0.397] | 0.182 [0.027, 0.361] | 0.249 | +209.0% |
| E6 (`SYNTHETIC pre`) | `log_ratio_otsu` | `refined_lee` | False | 0.393 [0.128, 0.650] | 0.338 [0.096, 0.580] | 0.499 | +3992.9% |

## 2. Paired Wilcoxon Tests vs. `static_db` (Holm-Bonferroni Corrected)

- `otsu_refined_lee` vs `static_db`: $W=4.0$, $p=0.4375$ (Holm $p=1.0$), rank-biserial $r=0.4667$
- `hsba_refined_lee` vs `static_db`: $W=6.0$, $p=0.8125$ (Holm $p=1.0$), rank-biserial $r=0.2$
- `gmm_mrf_refined_lee` vs `static_db`: $W=6.0$, $p=0.8125$ (Holm $p=1.0$), rank-biserial $r=-0.2$
- `log_ratio_otsu` vs `static_db`: $W=4.0$, $p=0.4375$ (Holm $p=1.0$), rank-biserial $r=-0.4667$

## 3. Research Question Answers (RQ1, RQ2, RQ4)

- **RQ1 (Speckle Filtering)**: Compare `otsu` (`none` vs `boxcar` vs `refined_lee` vs `gamma_map`) above; edge-preserving filters preserve Boundary F1.
- **RQ2 (Fixed vs. Adaptive vs. Change)**: `static_db` (E1) vs. adaptive `hsba` / `gmm_mrf` (E4) vs. bi-temporal `log_ratio_otsu` / `gamma_glrt_cfar` (E6).
- **RQ4 (Masking Effect)**: Compare `otsu + refined_lee` (`masked=False` vs `masked=True`) on commission error and IoU.

## 4. Leave-One-Event-Out (LOEO) — Held-Out `Bolivia_demo`

- **Tuning Events (zero leakage)**: `India_demo, Pakistan_demo, Ghana_demo, Spain_demo`
- **Selected Pipeline**: `kittler_illingworth` + `gamma_map` (train mean IoU = `0.435173`)
- **Held-Out `Bolivia_demo` Metrics**: IoU=`0.842478`, F1=`0.914506`, Boundary F1=`0.539643`, Area Err=`16.2095%`

## 5. Where It Fails (Top-3 Worst Chips)

Failure cases occur on low-contrast or fragmented water chips where thresholding either over-segments wet soil (high FP) or misses narrow/vegetated channels (high FN).

![Top-3 Worst Error Atlas](figures/m5_error_atlas_top3.png)
