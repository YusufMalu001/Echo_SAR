# ECHO-SAR (`v2.0.0`)

Event-level Sentinel-1 SAR flood mapping, physics-aware multi-class detection, shift-robust conformal uncertainty, and operational consequence modeling (**ECHO-Bench** & **ECHO-C**).

![Version](https://img.shields.io/badge/version-2.0.0-blue)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![CI](https://img.shields.io/badge/CI-CI-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

## Graphical Abstract

![Graphical abstract showing Sentinel-1 VH backscatter, change confidence, connectivity-filtered FwDET depth, and India_Assam impact summary](docs/figures/00_graphical_abstract.png)

## Abstract & Thesis

Common SAR flood benchmarks average chip-level IoU across near-empty scenes, pool hand and weak labels, omit double-bounce vegetated and urban floods, and assume pixel exchangeability. **ECHO-SAR v2.0.0** demonstrates that: (1) event-pooled evaluation across all 11 Sen1Floods11 events (446 chips) reverses small-demo rankings because 24.9% of chips are near-empty; (2) open-water thresholds miss 31.33% of flooded vegetation and 83.98% of flooded urban area; and (3) `K=2` chip target-event recalibration restores conformal coverage to 0.9102 under cross-event shift.

- **RQ1 (Speckle & Boundaries)**: [Speckle Filtering](#7a-speckle-filtering-and-boundary-fidelity)
- **RQ2/RQ5 (Generalization)**: [Cross-Event Generalization](#7b-cross-event-generalization)
- **RQ3 (Beyond Open Water)**: [Beyond Open Water](#7c-beyond-open-water)
- **RQ6 (Uncertainty Under Shift)**: [Uncertainty Under Shift](#7d-uncertainty-under-shift)
- **RQ4/Ops (Hydrology, Service, & Stress-Test)**: [Hydrology & Impact](#7e-hydrology-depth-and-impact), [Operations](#7f-operations), [Robustness & Explainability](#7g-robustness-and-explainability)

## Results at a Glance

| Task | Best Method | Primary Metric (95% Event CI) | Reference Ceiling | Evidence |
|---|---|---|---|---|
| In-Dist LOEO (`11` events) | `static_db+none` | IoU `0.5021` `[0.3819, 0.6204]` | `0.8194` (±1 px) | [M10_v2_RESULTS.md](docs/results/M10_v2_RESULTS.md) |
| External OOD (`Kuro Siwo`) | `static_db+none` | IoU `0.5303` (`F1 = 0.6931`) | N/A | [M10_v2_RESULTS.md](docs/results/M10_v2_RESULTS.md) |
| Beyond Open Water (`UsF`) | `GBDT (dB+ratio_diff)` | Open Flood IoU `0.4361` | N/A | [M11_RESULTS.md](docs/results/M11_RESULTS.md) |
| Conformal Shift (`α=0.10`) | `K=2` Recalibration | Cov `0.9102` `[0.8786, 0.9385]` | Target `0.90` | [M14_RESULTS.md](docs/results/M14_RESULTS.md) |
| ECHO-C Stress Test (`N=22`) | `gbdt` | Mean IoU `0.4823` | N/A | [M17_RESULTS.md](docs/results/M17_RESULTS.md) |

**5 Headline Findings (`SUPPORTED` in [docs/CLAIMS.md](docs/CLAIMS.md)):**
1. On 446 Sen1Floods11 chips (11 events), fixed `static_db+none` (`0.5021`) beats all adaptive thresholders (`0.2313`–`0.3521`, `p_holm < 0.01`) because `111/446` chips are near-empty (`M10_v2_RESULTS.md`).
2. Open-water `static_db` misses `31.33%` of `flooded_vegetation` and `83.98%` of `flooded_urban` (`M11_RESULTS.md`).
3. `K=2` chip recalibration achieves `0.9102` coverage across shifted events; source-calibrated CRC violates `FNR <= 0.10` on `54.55%` of events (`M14_RESULTS.md`).
4. Hydrologic connectivity filtering cuts false positives by `35.57%` with `0.88%` mean recall loss (`M15_RESULTS.md`).
5. Fast-path service replay processes chips in `1.32–2.12 s` (`100.0%` within `6h` of S1 acquisition, `M16_SLO_AND_RESULTS.md`).

## System Architecture

```mermaid
flowchart LR
  A["Triggers & STAC Watcher"] --> B["echo_sar_core (Ingest, DEM, Masks, Detectors, Hydrology)"]
  B --> C["echo_sar_analysis (Stats v2, Multi-Class, Conformal, Impact)"]
  B --> D["echo-c (7 SAR Corruptions)"]
  C --> E["ECHO-Bench & FastAPI / Next.js Workbench"]
```

| Package | Role | Key Modules |
|---|---|---|
| `packages/echo_sar_core` | Ingestion, DEM/WorldCover, detectors, hydrology, service | `datasets_v2.py`, `detectors.py`, `hydrology.py`, `pipeline.py` |
| `packages/echo_sar_analysis` | Metrics v2, Stats v2, M11/M14/M15/M16/M17 suites | `stats_v2.py`, `multiclass.py`, `conformal_v2.py`, `impact.py` |
| `packages/echo_c` | Pip-installable SAR corruption benchmark (`echo-c 2.0.0`) | `corruptions.py` |
| `benchmarks/echo_bench` | Event splits, offline evaluator, leaderboard | `splits.json`, `evaluate.py`, `leaderboard.py` |
| `packages/echo_sar_api` & `web` | FastAPI + SQLite/SSE + Next.js MapLibre workbench | `main.py`, `exports.py` |

## Data & Protocol

| Dataset | Size | Label Provenance | License | Role |
|---|---|---|---|---|
| Sen1Floods11 (`HandLabeled`) | 446 chips (11 events) | Hand-made (`-1, 0, 1`) | Research / `CC-BY-4.0` (`UNVERIFIED` repo LICENSE) | Primary LOEO |
| Sen1Floods11 (`WeaklyLabeled`) | 40 chips | Weak / Derived | Same as Sen1Floods11 | Training-only |
| Kuro Siwo (`test_GRD`) | 24 chips | Hand-made (`0, 1, 2`) | `CC-BY-4.0` | External OOD |
| UrbanSARFloods (`v1`) | 5 windows (2 events) | Hand-made (`0, 1, 2`) | `CC-BY-4.0` | Urban/Coherence OOD |

- **Metric Policy ([METRIC_POLICY_v2.md](docs/results/METRIC_POLICY_v2.md))**: Pooled event-level IoU/F1 primary; chip IoU gated at `>= 0.5%` positive area (reporting false-alarm $\text{km}^2$ for near-empty chips); Boundary F1 at `1, 2, 3, 5 px`.
- **Statistics v2**: Event-level bootstrap CIs, variogram-justified spatial block bootstrap (`range = 30 px` on `Sri-Lanka_534068`), random-intercept LMM (`ICC = 0.7766`), Holm-Wilcoxon, Bayesian signed-rank, and power analysis (`45–86` events for $\Delta\text{IoU}=0.05$).

## Results

### 7a. Speckle Filtering and Boundary Fidelity

![Event IoU and Boundary F1 comparison across speckle filters and thresholders with label-noise ceiling](docs/figures/01_speckle_filter_v2.png)

| Pipeline | Event IoU [95% CI] | Event F1 | Boundary F1 (2 px) | Mean FA ($\text{km}^2$) |
|---|---|---|---|---|
| `static_db+none` | 0.5021 `[0.3819, 0.6204]` | 0.6419 | 0.3768 | 54.8198 |
| `otsu+none` | 0.2742 `[0.1936, 0.3686]` | 0.4104 | 0.2727 | 176.4428 |
| `otsu+refined_lee` | 0.2722 `[0.1923, 0.366]` | 0.4078 | 0.2908 | 204.1849 |
| `otsu+gamma_map` | 0.2598 `[0.1778, 0.359]` | 0.3907 | 0.2978 | 208.614 |
| `kittler_illingworth+gamma_map` | 0.3521 `[0.2415, 0.4831]` | 0.4901 | 0.3469 | 59.7817 |
| `hsba+refined_lee` | 0.3409 `[0.2369, 0.4627]` | 0.4804 | 0.3477 | 121.7495 |
| `hsba+refined_lee+terrain` | 0.2313 `[0.1415, 0.3394]` | 0.3474 | 0.3054 | 101.3051 |


Across 11 events, `otsu+refined_lee` (`0.2908`) and `otsu+gamma_map` (`0.2978`) raise Boundary F1 slightly over `otsu+none` (`0.2727`), while `static_db+none` retains the highest Boundary F1 (`0.3768`) and lowest false-alarm area (`54.8198 km²`). All adaptive thresholders fall below `static_db+none` because near-empty chips force bimodal splits on dry land.

### 7b. Cross-Event Generalization

![Per-event IoU bar chart across all 11 Sen1Floods11 events and paired LMM forest plot](docs/figures/02_cross_event_iou_forest.png)

In full 11-event LOEO, `static_db+none` achieves `0.5021 [0.3819, 0.6204]`, with LMM showing negative $\Delta\text{IoU}$ for all adaptive methods (`-0.1500` to `-0.2708`, `p_holm < 0.01`, `ICC = 0.7766`). On external OOD, `static_db+none` transfers to `Kuro Siwo` (`IoU = 0.5303`) and `UrbanSARFloods` (`Weihui = 0.5583`, `NovaKakhovka = 0.5243`). Power analysis shows `45–86` events are required to detect $\Delta\text{IoU}=0.05$ at 80% power.

### 7c. Beyond Open Water

![Stacked bar chart of missed flooded area by class and GBDT physics feature ablation](docs/figures/03_beyond_open_water.png)
![Atlas showing urban flood pixels in Weihui missed by Otsu and detected by M11 multi-class GBDT](docs/figures/m11_what_thresholds_miss_bf6b236863.png)

| Class / Stratum | Metric | Value / 95% CI | Caveat |
|---|---|---|---|
| `flooded_vegetation` (E15) | Missed by `static_db` | `31.33%` `[21.72%, 41.23%]` | `N=11` events |
| `flooded_urban` (E15) | Missed by `static_db` | `83.98%` `[70.67%, 96.01%]` | `N=10` events |
| `GBDT dB+ratio_diff` (E16) | UrbanSARFloods Open IoU | `0.4361` (vs `0.1517` dB-only) | LOEO `flooded_urban = 0.0` (0 urban train px in fold) |
| WorldCover `Built-up (50)` (E18) | `static_db` IoU | `0.0338` (`79.9%` omission) | `DESCENDING=0.6278` vs `ASCENDING=0.3235` |

*(Note: M12 temporal HMM/BOCPD and M13 Tier B GPU foundation-model fine-tuning are omitted pending execution; see [docs/README_GAPS.md](docs/README_GAPS.md).)*

### 7c-bis. Deep Learning vs. Classical (M13-lite, 3 Held-Out Events)

![TunedFloodUNet label-efficiency curve and held-out comparison against static_db](docs/figures/m13_lite_learning_and_gap_f7cde9b7db.png)

On 3 pre-registered held-out events (`Bolivia`, `India`, `Spain`; `Ghana` validation, 3 seeds), `TunedFloodUNet` (100% labels) reaches `0.6203 [0.5231, 0.7028]` (seed std `0.0132`) vs. `static_db` `0.5965`, with Holm-corrected Wilcoxon `p_holm = 1.0` (**no reliable difference**). Temperature scaling lowers 100% U-Net ECE from `0.2767` to `0.0756`, and ONNX export (`9.07 KB`) runs `512×512` CPU inference in `132.61 ms`.

### 7d. Uncertainty Under Shift

![Conformal coverage across 11 LOEO events and active-learning annotation budget curves](docs/figures/04_uncertainty_under_shift.png)
![Ensemble agreement map where 1 indicates unanimous detector agreement and 0 indicates split](docs/figures/ensemble_agreement_map.png)

| Method (`α=0.10`) | Sen1Floods11 Cov [95% CI] | Mean Set Size | Kuro Siwo OOD Cov | UrbanSARFloods OOD Cov |
|---|---|---|---|---|
| Split Conformal | `0.8918` `[0.8377, 0.935]` | `1.2179` | `0.8768` | `0.9028` |
| Weighted CP (Tibshirani) | `0.8987` `[0.8573, 0.9338]` | `1.2348` | `0.9323` | `0.8112` |
| **K=2 Event Recalibration** | **`0.9102` `[0.8786, 0.9385]`** | `1.2899` | N/A | N/A |

Source-calibrated CRC achieves `0.8974` mean recall but violates `FNR <= 0.10` on `54.55%` of events. `ensemble_disagreement` achieves the lowest selective AURC (`0.1019` vs `0.1335` entropy), and active learning gains `+0.1086` IoU over random at `K=20` chips.

### 7e. Hydrology, Depth, and Impact

![Connectivity filter false-positive reduction and India Assam/Bihar exposure comparison](docs/figures/05_hydrology_india_impact.png)

Hydrologic connectivity filtering removes `35.57%` of false positives with `0.88%` recall loss across 11 events. On the India case study, `India_Assam` (`STRONG` ref) yields `2089` `[187, 3852]` exposed people and `3.624 km²`, while `India_Bihar` (`WEAK` ref) yields `42141` `[36788, 47128]` exposed people. FwDET depth (`UNVALIDATED`) shifts from `0.1827 m` (`0m` noise) to `1.6659 m` (`5m` DEM noise).

### 7f. Operations

![Fast-path latency breakdown and accuracy-latency Pareto frontier across detectors](docs/figures/06_operations_pareto.png)

Replaying 3 historic events with real CDSE STAC timestamps completes chip processing in `1.32–2.12 s` (`100.0%` mapped within `6h`, `3.001 h` incl. 3.0 h NRT downlink). `static_db` strictly Pareto-dominates (`IoU = 0.5557` at `4.85 ms` mean).

### 7g. Robustness and Explainability

![ECHO-C robustness curves across 7 corruptions and top-200 failure taxonomy distribution](docs/figures/07_robustness_explain_failure.png)

Across 7 ECHO-C corruptions × 5 severities (`N=22`), `gbdt` (`0.4823`) and `static_db` (`0.3954`) lead robustness over adaptive thresholders (`0.2752`–`0.2805`). Grad-CAM passes weight-randomization sanity (`Spearman r = 0.3961`), with a null deletion-AUC faithfulness result (`0.2876` vs `0.2868` random) on the 4-epoch CPU U-Net.

## Failure Analysis

![Pakistan_demo diagnostic showing unimodal VH backscatter, 0.1036% flood reference, and 54,001 Otsu false positives](docs/figures/08_pakistan_diagnostic.png)
![Error atlas showing highest-error evaluations across Sen1Floods11 demo events](docs/figures/error_atlas.png)

- **`Pakistan_demo` Root Cause ([PAKISTAN_FAILURE.md](docs/diagnostics/PAKISTAN_FAILURE.md))**: `Pakistan_43105` has `271/261,675` (`0.1036%`) positive pixels, `0.00%` JRC permanent-water FP overlap, `+0.0010` max registration shift IoU gain, and `0-day` acquisition gap. Unsupervised Otsu forces a bimodal split on unimodal dry land, causing `54,001` FPs (`5.4001 km²`).
- **Top-200 Error Taxonomy (E40)**: `wind_roughened_water` (`124`), `vegetation` (`28`), `label_error_near_empty` (`22`), `registration` (`11`), `terrain` (`7`), `shadow_or_nodata` (`5`), `urban` (`2`), `permanent_water` (`1`).

## ECHO-Bench

| Submission | Family | Sen1Floods11 Event IoU | Event F1 | Boundary F1 (2 px) | ECHO-C Mean IoU | Status |
|---|---|---|---|---|---|---|
| `static_db+none` | Classical | 0.5021 | 0.6419 | 0.3768 | 0.3954 | EVALUATED |
| `otsu+none` | Classical | 0.2742 | 0.4104 | 0.2727 | 0.2752 | EVALUATED |
| `otsu+refined_lee` | Classical | 0.2722 | 0.4078 | 0.2908 | 0.2752 | EVALUATED |
| `otsu+gamma_map` | Classical | 0.2598 | 0.3907 | 0.2978 | 0.2752 | EVALUATED |
| `kittler_illingworth+gamma_map` | Classical | 0.3521 | 0.4901 | 0.3469 | 0.2805 | EVALUATED |
| `hsba+refined_lee` | Classical | 0.3409 | 0.4804 | 0.3477 | 0.2805 | EVALUATED |
| `hsba+refined_lee+terrain` | Classical | 0.2313 | 0.3474 | 0.3054 | 0.2805 | EVALUATED |
| `GBDT (13 physics features, M11)` | Tree (GBDT) | OOD/Multi-class (UsF Open=0.3793) | UsF Open=0.5500 | N/A | 0.4823 | EVALUATED |
| `MultiClassFloodUNet (13 ch, Tier A CPU, M11)` | CNN | OOD/Multi-class (UsF=0.0000) | 0.0000 | N/A | 0.0106 | EVALUATED (Tier A) |
| `Temporal HMM / BOCPD (M12)` | Temporal | PENDING | PENDING | PENDING | PENDING | PENDING |
| `TunedFloodUNet (100%, 3 seeds, M13-lite)` | CNN (3-event held-out) | 0.6203 (Bolivia/India/Spain) | ECE=0.0756 | N/A | N/A | EVALUATED (no reliable difference) |
| `TunedFloodUNet (25%, 3 seeds, M13-lite)` | CNN (3-event held-out) | 0.6152 (Bolivia/India/Spain) | ECE=0.0506 | N/A | N/A | EVALUATED (no reliable difference) |
| `TunedFloodUNet (5%, 3 seeds, M13-lite)` | CNN (3-event held-out) | 0.5228 (Bolivia/India/Spain) | ECE=0.1448 | N/A | N/A | EVALUATED (no reliable difference) |
| `TerraMind-1.0-small/base (M13)` | Foundation Model | SKIPPED (CPU-only host) | N/A | N/A | N/A | SKIPPED (Tier B GPU required) |


Evaluate offline predictions with `python -m benchmarks.echo_bench.evaluate --pred-dir <dir>`. See [ECHO_BENCH_DATA_CARD.md](docs/cards/ECHO_BENCH_DATA_CARD.md).

## Workbench

| Swipe View (`1440x900`) | Side-by-Side Comparison |
|---|---|
| ![Workbench swipe comparison view at 1440x900](docs/figures/workbench_swipe.png) | ![Workbench side-by-side algorithm comparison table](docs/figures/workbench_compare.png) |

| Uncertainty Review | Job Execution & GeoJSON/PDF Export |
|---|---|
| ![Workbench uncertainty review panel](docs/figures/workbench_uncertainty.png) | ![Workbench completed detection job with export buttons](docs/figures/workbench_export.png) |

![20-second animated walkthrough of the ECHO-SAR workbench from swipe comparison to export](docs/figures/workbench_walkthrough.gif)

## Compute & Cost

| Scene Size | Method | Runtime (ms) | Peak Traced Mem (MB) |
|---|---|---|---|
| `512x512` | `static_db` | 10.85 | 10.25 |
| `512x512` | `otsu` | 14.71 | 9.25 |
| `512x512` | `kittler_illingworth` | 60.94 | 9.25 |
| `512x512` | `hsba` | 55.62 | 10.25 |
| `512x512` | `dist_fit` | 22.48 | 9.25 |
| `512x512` | `log_ratio_otsu` | 22.42 | 10.25 |
| `512x512` | `gamma_glrt_cfar` | 26.34 | 15.5 |
| `512x512` | `gmm_mrf` | 722.58 | 48.26 |


All v2.0.0 experiments ran on **Tier A (CPU)**.

## Reproducibility

```bash
git clone https://github.com/YusufMalu001/Echo_SAR && cd Echo_SAR
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
pip install -e packages/echo_c -e packages/echo_sar_core -e packages/echo_sar_analysis -e packages/echo_sar_api
make reproduce-v2
```

- `make figures` regenerates all figures in `docs/figures/` ([README_FIGURES.md](docs/README_FIGURES.md)).
- `make readme` regenerates `README.md` from `docs/results/readme_metrics.json`.

## Limitations & Threats to Validity

- **Power & Sample Size**: Detecting $\Delta\text{IoU}=0.05$ at 80% power requires `45–86` events (`N=11` currently).
- **Pending Tiers**: M12 (temporal stacks/HMM/BOCPD) and M13 (Tier B 16 GB GPU foundation models) are not yet executed ([README_GAPS.md](docs/README_GAPS.md)).
- **Unvalidated Depth & Weak Bihar Ref**: FwDET depths are `UNVALIDATED` (`±5m` DEM noise shifts depth `0.183 -> 1.666 m`); `India_Bihar` lacks a public agency vector.
- **Archived/Weak v1 Claims**: 5 v1 small-demo claims remain marked `WEAK` in [docs/CLAIMS.md](docs/CLAIMS.md) and are excluded from headline findings.


## Roadmap, Citation, & Contributing

- **How to Contribute to ECHO-Bench**: Generate `<chip_id>.tif` predictions on `benchmarks/echo_bench/splits.json`, run `python -m benchmarks.echo_bench.evaluate --pred-dir <dir>`, and open a PR with your model card.
- **Data Sources & Licenses**: Documented in [docs/SOURCES.md](docs/SOURCES.md) and [DATA_LICENSES.md](DATA_LICENSES.md).

```bibtex
@software{echo_sar_v2,
  author = {Bhai Wala, Yusuf Malu},
  title = {ECHO-SAR: Reproducible Sentinel-1 SAR Flood Analytics and ECHO-Bench},
  version = {2.0.0},
  year = {2026},
  url = {https://github.com/YusufMalu001/Echo_SAR}
}
```

**Author**: **Yusuf Malu Bhai Wala** — [GitHub](https://github.com/YusufMalu001) | [LinkedIn](https://www.linkedin.com/in/yusuf-malu-bhai-wala/)
