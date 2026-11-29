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

## M10 v2 Claims (Full Sen1Floods11 + External OOD + v2 Metric Policy)

| Claim | Evidence File | Commit | Status | Reason |
|---|---|---|---|---|
| `Pakistan_demo` (`Pakistan_43105`) collapse (`IoU = 0.0005`) is caused by near-empty reference (`0.1036%` positive, 271 px) triggering unimodal Otsu false alarms (`5.4001 km²`), not JRC permanent water (`0.00%` overlap), misregistration (`+0.0010` max shift gain), or acquisition gap (`0 days`). | `docs/diagnostics/PAKISTAN_FAILURE.md` | `m10-complete` | `SUPPORTED` | Verified directly from raw `S1Hand`, `LabelHand`, `JRCWaterHand`, `CopernicusDEM`, and `Sen1Floods11_Metadata.geojson`. |
| On full 11-event Sen1Floods11 (`446` chips, pooled event-level IoU), fixed `static_db+none` (`0.5021 [0.3819, 0.6204]`) outperforms adaptive bimodal thresholders (`kittler_illingworth+gamma_map`: `0.3521`, `hsba+refined_lee`: `0.3409`, `otsu+refined_lee`: `0.2722`; LMM & Wilcoxon `p_holm < 0.01`) because `24.9%` of chips are near-empty (`<0.5%` positive). | `docs/results/M10_v2_RESULTS.md` | `m10-complete` | `SUPPORTED` | Computed across all 446 hand-labeled chips and 11 events with LMM (`ICC=0.7766`), Holm-Wilcoxon, and Bayesian signed-rank. |
| `static_db+none` transfers to external OOD test sets with event-pooled `IoU = 0.5303` on Kuro Siwo (24 chips) and `0.5583` / `0.5243` on UrbanSARFloods (`Weihui` / `NovaKakhovka`), with `43.27%` omission on `Weihui` urban flood. | `docs/results/M10_v2_RESULTS.md` | `m10-complete` | `SUPPORTED` | Directly measured on cached OOD manifests (`kuro_siwo_ood.json`, `urbansarfloods_ood.json`). |
| Label-noise ceiling on Sen1Floods11 (`±1 px` boundary jitter oracle) is `IoU = 0.8194` (`0.7059` at `±2 px`); detecting $\Delta\text{IoU} = 0.05$ at 80% power requires `45–86` events. | `docs/results/M10_v2_RESULTS.md` | `m10-complete` | `SUPPORTED` | Computed via `label_dilation_erosion_oracle` and `power_analysis_paired_iou` on 446 chips / 11 events. |

## M11 Claims (Multi-Class, Bright Floods, Coherence, & Stratification)

| Claim | Evidence File | Commit | Status | Reason |
|---|---|---|---|---|
| Open-water thresholding (`static_db`) misses `31.33% [21.72%, 41.23%]` of `flooded_vegetation` ($N=11$ events) and `83.98% [70.67%, 96.01%]` of `flooded_urban` ($N=10$ events), exceeding the `>20%` pre-registered threshold. | `docs/results/M11_RESULTS.md` | `m11-complete` | `SUPPORTED` | Measured across 44 stratified Sen1Floods11 + 5 UrbanSARFloods chips with event-level bootstrap 95% CIs. |
| Adding bi-temporal `ratio_diff` features to GBDT raises UrbanSARFloods LOEO `open_flood_water` IoU from `0.1517` to `0.4361`, while LOEO `flooded_urban` scores `0.0` when held-out `Weihui` is the sole urban-flood event (unsupervised `bright_flood_cfar` reaches `0.0391`). | `docs/results/M11_RESULTS.md` | `m11-complete` | `SUPPORTED` | Directly observed in `m11_summary.json` (config `bf6b236863`); negative LOEO urban result reported as deliverable. |
| Adding SLC coherence in 2-event UrbanSARFloods LOEO yields $\Delta\text{IoU} = -0.0199$ on `open_flood_water` (`6.5–7.4 GB/event` full SLC size), while `Built-up (50)` WorldCover stratum shows `IoU = 0.0338` (`79.90%` omission). | `docs/results/M11_RESULTS.md` | `m11-complete` | `SUPPORTED` | Directly observed in E17 and E18 (`m11_summary.json`). |

## M14 Claims (Conformal Under Shift, CRC, Selective Prediction, & Active Learning)

| Claim | Evidence File | Commit | Status | Reason |
|---|---|---|---|---|
| On 11-event Sen1Floods11 LOEO ($\alpha=0.10$), $K=2$ chip target-event recalibration achieves `0.9102 [0.8786, 0.9385]` coverage; Weighted CP achieves `0.8987` on Sen1Floods11 and `0.9323` on Kuro Siwo OOD (vs `0.8768` Split), but drops to `0.8112` on UrbanSARFloods under concept shift. | `docs/results/M14_RESULTS.md` | `m14-complete` | `SUPPORTED` | Directly observed in `m14_summary.json` (config `a4bde883a7`). |
| Source-calibrated CRC (target recall `0.90`) achieves `0.8974` mean unseen-event recall but violates `FNR <= 0.10` on `54.55%` (6/11) of individual events; `ensemble_disagreement` achieves lowest selective-prediction AURC (`0.1019` vs `0.1335`); active learning beats random at $K=5, 10, 20$ (`+0.0308` to `+0.1086` IoU). | `docs/results/M14_RESULTS.md` | `m14-complete` | `SUPPORTED` | Directly observed in E29, E30, E31 (`m14_summary.json`). |

## M15 Claims (Hydrology, FwDET Depth, Exposure, & India Case Study)

| Claim | Evidence File | Commit | Status | Reason |
|---|---|---|---|---|
| Hydrologic connectivity filtering reduces false positives by `35.57%` on average across 11 Sen1Floods11 events with `0.88%` mean recall loss (`< 2%` on every event), improving pooled IoU on 11/11 events. | `docs/results/M15_RESULTS.md` | `m15-complete` | `SUPPORTED` | Directly observed in E32 (`m15_summary.json`, config `9e11fc3e07`). |
| FwDET depth (`UNVALIDATED`) on `India_Assam` shifts from `0.1827 m` (`0m` noise) to `1.6659 m` (`5m` DEM noise); ensemble-propagated impact estimates yield `2,089 [187, 3,853]` exposed people in `India_Assam` (`STRONG` ref) and `42,141 [36,788, 47,128]` in `India_Bihar` (`WEAK` ref). | `docs/results/M15_RESULTS.md` | `m15-complete` | `SUPPORTED` | Directly observed in E33 & E34 (`m15_summary.json`) with automated PDF + `.gpkg` artifacts. |

## M16 Claims (Operational Service, Replay Harness, & SLOs)

| Claim | Evidence File | Commit | Status | Reason |
|---|---|---|---|---|
| Fast-path service (`static_db` + cached DEM connectivity) processes 512×512 chips in `1.32–2.12 s` (`4.85 ms` detection) and replays 3 historic events (`India_demo`, `Bolivia_demo`, `Spain_demo`) within `3.001 h` of S1 acquisition (`100%` within `6h` and before peak, assuming 3.0 h NRT downlink). | `docs/results/M16_SLO_AND_RESULTS.md` | `m16-complete` | `SUPPORTED` | Directly observed in `m16_summary.json` (config `5dcb2bf1cf`) using real CDSE STAC timestamps. |
| `static_db` Pareto-dominates E36 accuracy–latency (`IoU = 0.5557`, `4.85 ms` mean) over `otsu` (`0.2316`, `8.40 ms`), `kittler_illingworth` (`0.3760`, `15.12 ms`), `hsba` (`0.3760`, `22.48 ms`), and `gmm_mrf` (`0.2452`, `487.04 ms`). | `docs/results/M16_SLO_AND_RESULTS.md` | `m16-complete` | `SUPPORTED` | Directly observed across 30 Sen1Floods11 chips in `m16_summary.json`. |

## M17 Claims (ECHO-C Robustness, Explainability, & Failure Taxonomy)

| Claim | Evidence File | Commit | Status | Reason |
|---|---|---|---|---|
| Under ECHO-C (7 corruptions × 5 severities, $N=22$ chips), `gbdt` (`0.4823`) and `static_db` (`0.3954`) retain higher mean IoU than adaptive thresholders (`hsba`/`kittler_illingworth` `0.2805`, `otsu` `0.2752`) and 4-epoch CPU `unet` (`0.0106`). | `docs/results/M17_RESULTS.md` | `m17-complete` | `SUPPORTED` | Directly observed in `m17_summary.json` (config `c3acab00ac`). |
| Top-200 highest-error Sen1Floods11 chips decompose into `wind_roughened_water` (62.0%), `vegetation` (14.0%), `label_error_near_empty` (11.0%), `registration` (5.5%), `terrain` (3.5%), `shadow_or_nodata` (2.5%), `urban` (1.0%), and `permanent_water` (0.5%). | `docs/results/M17_RESULTS.md` | `m17-complete` | `SUPPORTED` | Directly observed in E40 (`m17_summary.json`). |

## M13-lite Claims (Tuned U-Net vs. Classical on 3 Held-Out Events)

| Claim | Evidence File | Commit | Status | Reason |
|---|---|---|---|---|
| On 3 pre-registered held-out events (`Bolivia`, `India`, `Spain`; `Ghana` val, 3 seeds), `TunedFloodUNet` (100% labels) achieves `0.6203 [0.5231, 0.7028]` (seed std `0.0132`) vs. `static_db` `0.5965`; Holm-corrected paired Wilcoxon yields `p_holm = 1.0` (`no reliable difference`). | `docs/results/M13_LITE_RESULTS.md` | `m13-lite-complete` | `SUPPORTED` | Directly observed in `m13_lite_summary.json` (config `f7cde9b7db`). |
| Temperature scaling on `Ghana` lowers `TunedFloodUNet` (100%) held-out ECE from `0.2767` to `0.0756` (`0.0506` at 25% labels); ONNX export (`9.07 KB`) runs `512×512` CPU inference in `132.61 ms`. | `docs/results/M13_LITE_RESULTS.md` | `m13-lite-complete` | `SUPPORTED` | Directly measured in `m13_lite_summary.json` via ONNX Runtime CPU. |
