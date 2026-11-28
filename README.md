# ECHO-SAR (`v1.0.0`)

Reproducible Sentinel-1 SAR geospatial analytics and flood extent mapping platform.
Owner: **Yusuf Malu Bhai Wala** (`YusufMalu001`).

## 60-Second Quickstart

```bash
git clone https://github.com/YusufMalu001/Echo_SAR && cd Echo_SAR
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
pip install -e packages/echo_sar_core -e packages/echo_sar_analysis -e packages/echo_sar_api
make reproduce
```

Or launch the full stack (API + worker + TiTiler + Next.js workbench):

```bash
docker compose up --build
# Open http://localhost:3000 (API docs at http://localhost:8000/docs)
```

## Verified Headline Results

All metrics below are generated directly from repo code (`docs/results/M5_RESULTS.md`, `docs/results/M6_RESULTS.md`, `docs/results/m8_benchmarks.md`):

- **Speckle Filtering (RQ1, `M5_RESULTS.md`)**: On Otsu thresholding across 5 demo events, `gamma_map` (`IoU = 0.461 [0.183, 0.738]`, `Boundary F1 = 0.434`) and `refined_lee` (`IoU = 0.447 [0.154, 0.740]`, `Boundary F1 = 0.430`) achieve higher mean IoU than unfiltered `none` (`IoU = 0.367 [0.124, 0.641]`, `Boundary F1 = 0.332`), though 95% CIs overlap at $N=5$.
- **Classical LOEO Generalization (RQ2/RQ5, `M5_RESULTS.md`)**: Zero-leakage tuning on `[India_demo, Pakistan_demo, Ghana_demo, Spain_demo]` selects `kittler_illingworth + gamma_map`, achieving **`IoU = 0.8425`**, **`F1 = 0.9145`**, **`Boundary F1 = 0.5396`** on held-out `Bolivia_demo`.
- **Optical vs. SAR Under Clouds (E9 `SYNTHETIC`, `M6_RESULTS.md`)**: Simulated Sentinel-2 NDWI beats SAR under clear skies (`IoU = 0.6013` at `0%` cloud) but crosses below SAR (`0.4473`) at **`40.0%` cloud cover** (`0.3974`).
- **Classical vs. Small CPU U-Net (E12, `M6_RESULTS.md`)**: On 4-event CPU training (`2.823s`), `SmallFloodUNet` scores `IoU = 0.1241` on held-out `Bolivia_demo` vs. `0.8425` for classical `kittler_illingworth + gamma_map`.
- **Uncertainty & Ensemble Agreement (E11, `M6_RESULTS.md`)**: Split conformal (`alpha=0.10`) guarantees `0.900` coverage in-distribution but degrades to `0.6124` under OOD shift (`Bolivia_demo`); 4-detector ensemble agreement predicts correctness (`95.59%` unanimous accuracy vs. `46.13%` split).
- **CPU Runtime (`m8_benchmarks.md`, `512x512`)**: `otsu` `14.71 ms` (`9.25 MB`), `hsba` `55.62 ms` (`10.25 MB`), `gmm_mrf` `722.58 ms` (`48.26 MB`).

## Figures & Workbench

| Pipeline Overview (`Bolivia_demo`) | LOEO Prediction vs. Reference |
|---|---|
| ![Hero Flood Panel](docs/figures/hero_flood_panel.png) | ![LOEO Bolivia Overlay](docs/figures/loeo_bolivia_overlay.png) |

| Speckle Filter Comparison (`India_demo`) | Optical vs. SAR Cloud Crossover (`SIMULATED`) |
|---|---|
| ![Speckle Filter Comparison](docs/figures/speckle_filter_comparison.png) | ![Cloud Crossover](docs/figures/cloud_crossover.png) |

| Reliability & Conformal Coverage | Detector Ensemble Agreement |
|---|---|
| ![Reliability and Coverage](docs/figures/reliability_and_coverage.png) | ![Ensemble Agreement](docs/figures/ensemble_agreement_map.png) |

| Top-6 Error Atlas | Interactive Next.js Workbench |
|---|---|
| ![Error Atlas](docs/figures/error_atlas.png) | ![Workbench Swipe](docs/figures/workbench_swipe.png) |

*(See [docs/FIGURE_GAPS.md](docs/FIGURE_GAPS.md) for source-data notes on `SYNTHETIC` pre-flood and uncached DEM fields.)*

## Repository Layout
- `packages/echo_sar_core` — Ingestion, preprocessing, speckle filters, masks, 11 detectors, Typer CLI (`echo-sar`)
- `packages/echo_sar_analysis` — Signal stats, validation metrics, LOEO, U-Net & conformal uncertainty
- `packages/echo_sar_api` — FastAPI + SQLite jobs + SSE + COG/GeoJSON/PDF exports
- `packages/echo_sar_web` — Next.js + Tailwind + MapLibre GL workbench
- `docs/` — Architecture, research literature, milestone reports (`M0`–`M8`), method/data/model cards, paper
