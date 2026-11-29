# ECHO-SAR Claims Ledger (`docs/CLAIMS.md`)

> Maintained under **ECHO-SAR v2 Addendum Rule 8**.
> - **README, paper, and posts** may contain only `SUPPORTED` claims; `WEAK` claims must be worded as trends; `UNSUPPORTED` claims must be removed or corrected.
> - Statuses: `SUPPORTED` | `WEAK` | `UNSUPPORTED`.

## Seeded Claims from `README.md` (`v1.0.1-audited` / `fa39567`)

| Claim | Evidence File | Commit | Status | Reason |
|---|---|---|---|---|
| On Otsu thresholding across 5 demo events, `gamma_map` (`IoU = 0.461 [0.183, 0.738]`, `Boundary F1 = 0.434`) and `refined_lee` (`IoU = 0.447 [0.154, 0.740]`, `Boundary F1 = 0.430`) achieve higher mean IoU than unfiltered `none` (`IoU = 0.367 [0.124, 0.641]`, `Boundary F1 = 0.332`), though 95% CIs overlap at $N=5$. | `docs/results/M5_RESULTS.md` | `2b18fd0` | `WEAK` | 95% scene-level bootstrap CIs overlap at $N=5$ (paired Wilcoxon Holm $p=1.0$); directional trend only until tested on full Sen1Floods11. |
| Zero-leakage tuning on `[India_demo, Pakistan_demo, Ghana_demo, Spain_demo]` selects `kittler_illingworth + gamma_map`, achieving `IoU = 0.8425`, `F1 = 0.9145`, `Boundary F1 = 0.5396` on held-out `Bolivia_demo`. | `docs/results/M5_RESULTS.md` | `2b18fd0` | `WEAK` | Reproducible zero-leakage run, but held-out evaluation is a single demo chip ($N=1$ event) rather than multi-event LOEO. |
| Simulated Sentinel-2 NDWI beats SAR under clear skies (`IoU = 0.6013` at `0%` cloud) but crosses below SAR (`0.4473`) at `40.0%` cloud cover (`0.3974`). | `docs/results/M6_RESULTS.md` | `fa39567` | `WEAK` | Uses `SYNTHETIC` Sentinel-2 NDWI and random cloud masks on $N=5$ chips with overlapping 95% CIs (`[0.2128, 0.5475]` vs `[0.1541, 0.7405]`). |
| On 4-event CPU training (`2.823s`), `SmallFloodUNet` scores `IoU = 0.1241` on held-out `Bolivia_demo` vs. `0.8425` for classical `kittler_illingworth + gamma_map`. | `docs/results/M6_RESULTS.md` | `fa39567` | `WEAK` | Trained on 4 demo chips on CPU (`3.395s` in `M6_RESULTS.md` vs `2.823s` in `README.md`) and tested on 1 chip; does not measure GPU/full-data CNN capacity. |
| Split conformal (`alpha=0.10`) guarantees `0.900` coverage in-distribution but degrades to `0.6124` under OOD shift (`Bolivia_demo`); 4-detector ensemble agreement predicts correctness (`95.59%` unanimous accuracy vs. `46.13%` split). | `docs/results/M6_RESULTS.md` | `fa39567` | `WEAK` | Computed on 1 OOD chip (`Bolivia_demo`) without spatial block bootstrap for pixel-level uncertainty or multi-event OOD evaluation. |
| CPU runtime (`512x512`): `otsu` `14.71 ms` (`9.25 MB`), `hsba` `55.62 ms` (`10.25 MB`), `gmm_mrf` `722.58 ms` (`48.26 MB`). | `docs/results/m8_benchmarks.md` | `e3c5677` | `SUPPORTED` | Directly measured by repo benchmark code on `512x512` inputs with exact match across `m8_benchmarks.md` and `README.md`. |
| `make reproduce` regenerates v1 demo pipeline results and passes the v1 test suite (`62 passed`, byte-identical `m5_results.parquet`). | `docs/AUDIT_REPORT.md` | `2b18fd0` | `SUPPORTED` | Verified in clean-clone audit (`v1.0.1-audited`). |
