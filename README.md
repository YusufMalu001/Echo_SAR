# ECHO-SAR (`v2.0.0`)

Reproducible Sentinel-1 SAR geospatial analytics, event-level benchmarking (**ECHO-Bench**), corruption stress-testing (**ECHO-C**), shift-robust conformal uncertainty, and operational flood impact platform.  
Owner: **Yusuf Malu Bhai Wala** (`YusufMalu001`).

## 60-Second Quickstart

```bash
git clone https://github.com/YusufMalu001/Echo_SAR && cd Echo_SAR
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
pip install -e packages/echo_c -e packages/echo_sar_core -e packages/echo_sar_analysis -e packages/echo_sar_api
make reproduce-v2
```

Or launch the full stack (API + worker + TiTiler + Next.js workbench + replay):

```bash
docker compose up --build
docker compose --profile replay run --rm replay
```

## Verified Headline Results (`SUPPORTED` in [docs/CLAIMS.md](docs/CLAIMS.md))

- **Full 11-Event Sen1Floods11 (`446` chips, `M10_v2_RESULTS.md`)**: Under pooled event-level IoU, fixed `static_db+none` (`IoU = 0.5021 [0.3819, 0.6204]`, `F1 = 0.6419`) outperforms adaptive bimodal thresholders (`kittler_illingworth+gamma_map`: `0.3521`, `hsba+refined_lee`: `0.3409`, `otsu+refined_lee`: `0.2722`; LMM & Holm-Wilcoxon `p_holm < 0.01`) because `111/446` (`24.9%`) chips are near-empty (`< 0.5%` flood).
- **External OOD Transfer (`M10_v2_RESULTS.md`)**: `static_db+none` achieves `IoU = 0.5303` on `Kuro Siwo` (`24` chips) and `0.5583` / `0.5243` on `UrbanSARFloods` (`Weihui` / `NovaKakhovka`), with `43.27%` omission on `Weihui` urban floods.
- **Label-Noise Ceiling & Power (`M10_v2_RESULTS.md`)**: `±1 px` boundary-jitter oracle ceiling is `IoU = 0.8194` (`0.7059` at `±2 px`); detecting $\Delta\text{IoU}=0.05$ at 80% power requires `45–86` events.
- **What Thresholds Miss (`M11_RESULTS.md`)**: Open-water `static_db` misses **`31.33% [21.72%, 41.23%]`** of `flooded_vegetation` and **`83.98% [70.67%, 96.01%]`** of `flooded_urban`. Adding `ratio_diff` raises GBDT `open_flood_water` LOEO IoU from `0.1517` to `0.4361`.
- **Conformal Under Shift (`M14_RESULTS.md`)**: $K=2$ chip target-event recalibration restores coverage to **`0.9102 [0.8786, 0.9385]`** across 11 LOEO events; Weighted CP achieves `0.9323` on `Kuro Siwo` OOD (vs `0.8768` Split); `ensemble_disagreement` achieves lowest selective AURC (`0.1019`).
- **Hydrology & India Consequence (`M15_RESULTS.md`)**: Connectivity filtering cuts false positives by **`35.57%`** (`0.88%` recall loss) across 11 events. Ensemble impact estimates yield `2,089 [187, 3,853]` exposed people in `India_Assam` (`STRONG` ref) and `42,141 [36,788, 47,128]` in `India_Bihar` (`WEAK` ref).
- **Service Replay & ECHO-C (`M16_SLO_AND_RESULTS.md`, `M17_RESULTS.md`)**: Fast path processes chips in `1.32–2.12 s` (`3.001 h` acq-to-map incl. 3.0 h NRT downlink). Under ECHO-C (7 corruptions × 5 severities), `gbdt` (`0.4823`) and `static_db` (`0.3954`) lead robustness; top-200 errors are dominated by `wind_roughened_water` (`62.0%`), `vegetation` (`14.0%`), and `near_empty` (`11.0%`).
- **CPU Runtime (`m8_benchmarks.md`, `512x512`)**: `static_db` `10.85 ms` (`10.25 MB`), `otsu` `14.71 ms` (`9.25 MB`), `hsba` `55.62 ms` (`10.25 MB`), `gmm_mrf` `722.58 ms` (`48.26 MB`).

## Repository Layout
- `packages/echo_sar_core` — Ingestion, preprocessing, speckle, masks, hydrology, 11+ detectors, service triggers/watcher
- `packages/echo_sar_analysis` — Metrics v2, Stats v2, multi-class GBDT/U-Net, conformal shift, impact, replay, explainability
- `packages/echo_c` — Pip-installable SAR corruption benchmark (`echo-c 2.0.0`)
- `benchmarks/echo_bench` — Fixed event splits, offline evaluator, and leaderboard generator
- `packages/echo_sar_api` & `packages/echo_sar_web` — FastAPI backend + Next.js MapLibre workbench
- `docs/` — Milestone reports (`M0`–`M18`), [CLAIMS.md](docs/CLAIMS.md), [SOURCES.md](docs/SOURCES.md), [paper/](docs/paper/REPORT.md), [outreach/](docs/outreach/)
