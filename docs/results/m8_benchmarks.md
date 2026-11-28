# ECHO-SAR Runtime & Peak Memory Benchmarks

| Scene Size | Method | Runtime (ms) | Peak Traced Mem (MB) |
|---|---|---|---|
| 64x64 | `static_db` | 0.22 | 0.16 |
| 64x64 | `otsu` | 0.78 | 0.15 |
| 64x64 | `kittler_illingworth` | 25.06 | 0.15 |
| 64x64 | `hsba` | 26.0 | 0.19 |
| 64x64 | `dist_fit` | 8.54 | 0.24 |
| 64x64 | `log_ratio_otsu` | 0.86 | 0.17 |
| 64x64 | `gamma_glrt_cfar` | 0.79 | 0.25 |
| 64x64 | `gmm_mrf` | 13.32 | 0.76 |
| 256x256 | `static_db` | 2.24 | 2.56 |
| 256x256 | `otsu` | 4.17 | 2.38 |
| 256x256 | `kittler_illingworth` | 26.72 | 2.38 |
| 256x256 | `hsba` | 29.29 | 2.88 |
| 256x256 | `dist_fit` | 10.25 | 2.31 |
| 256x256 | `log_ratio_otsu` | 5.05 | 2.63 |
| 256x256 | `gamma_glrt_cfar` | 6.07 | 3.88 |
| 256x256 | `gmm_mrf` | 181.34 | 12.07 |
| 512x512 | `static_db` | 10.85 | 10.25 |
| 512x512 | `otsu` | 14.71 | 9.25 |
| 512x512 | `kittler_illingworth` | 60.94 | 9.25 |
| 512x512 | `hsba` | 55.62 | 10.25 |
| 512x512 | `dist_fit` | 22.48 | 9.25 |
| 512x512 | `log_ratio_otsu` | 22.42 | 10.25 |
| 512x512 | `gamma_glrt_cfar` | 26.34 | 15.5 |
| 512x512 | `gmm_mrf` | 722.58 | 48.26 |
