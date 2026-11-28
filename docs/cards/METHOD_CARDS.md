# Method Cards (`echo_sar_core.detect`)

| Method | Type | Assumptions | Strengths | Failure Modes |
|---|---|---|---|---|
| `static_db` | Fixed threshold | Global dB cutoff separates water (`VH <= -20.5 dB`) | Zero variance, fast (`10.85 ms` @ 512²) | Sensitive to incidence angle, wind, & calibration bias |
| `otsu` | Global histogram | Bimodal water/land histogram | Parameter-free, `14.71 ms` @ 512² | Fails when water fraction `<5%` or `>95%` |
| `kittler_illingworth` | Minimum error | Mixture of 2 Gaussians in dB | Handles unequal class variances | Under-segments when variances diverge strongly |
| `hsba` | Hierarchical split | Local quadtree tiles contain bimodal edges (`Ashman D >= 2`) | Robust to small flood fractions, `55.62 ms` @ 512² | Over-splits homogeneous deserts; needs region growing for veg |
| `dist_fit` | 2-comp EM | Gaussian mixture in dB | Smooth probabilistic boundary | Sensitive to initialization on unimodal chips |
| `log_ratio_otsu` | Bi-temporal | Pre-flood scene is dry & orbit-matched | Suppresses permanent radar shadows | Fails if pre-flood scene has seasonal water |
| `log_ratio_ki` | Bi-temporal | Pre/post log-ratio is bimodal Gaussian | Minimum-error change cutoff | Under-segments subtle backscatter drops |
| `gamma_glrt_cfar` | Statistical GLRT | Gamma-distributed speckle with known `looks` | Explicit false-alarm rate (`pfa`) control | High omission when `looks` is overestimated |
| `gmm_mrf` | Unsupervised MRF | Spatial Ising smoothness + 2-class GMM | Reduces isolated speckle islands | Slowest (`722.58 ms` @ 512²); over-smooths thin streams |
| `timeseries_z` | Multi-temporal | Median/MAD baseline represents dry state | Robust to outlier pre-flood scenes | Requires `T >= 2` co-registered baseline frames |
| `timeseries_student_t` | Multi-temporal | Student-t residuals around baseline | Heavy-tail robustness for small `T` | Sensitive to seasonal phenology if `T` spans months |
