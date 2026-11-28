# Milestone M7 Report — FastAPI Backend, Next.js Workbench, & Docker Compose

**Date**: 2026-11-28  
**Milestone**: M7

---

## 1. What Was Built

- **FastAPI Backend (`echo_sar_api`)**:
  - [main.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_api/src/echo_sar_api/main.py): Endpoints for `/health`, `/events`, `/events/{event}/scenes`, `/jobs/preprocess`, `/jobs/detect`, `/jobs`, `/jobs/{job_id}`, `/jobs/{job_id}/events` (SSE progress), `/results`, `/metrics`, `/compare`, `/exports/{job_id}/geojson|geotiff|pdf`, and `/layers/{event}/{layer}.png`.
  - [db.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_api/src/echo_sar_api/db.py): Persistent SQLite job store (`JobStore`) + `ThreadPoolExecutor` background worker so compute never blocks the async event loop.
  - [exports.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_api/src/echo_sar_api/exports.py): GeoJSON polygon vectorization (`rasterio.features.shapes`), GeoTIFF download, and Matplotlib `PdfPages` technical report generator.
  - Committed OpenAPI spec: [docs/api/openapi.json](file:///home/yusuf/Desktop/Echo_SAR/docs/api/openapi.json).
- **Next.js + Tailwind + MapLibre GL Frontend (`echo_sar_web`)**:
  - [EchoSarWorkbench.tsx](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_web/src/components/EchoSarWorkbench.tsx): Event browser & scene inspector, pre/filtered swipe & side-by-side comparison, live speckle filter & window controls, overlay mask toggles, 4-method algorithm comparison table, "Review Uncertain Areas" panel, async detection runner (SSE), GeoJSON/GeoTIFF/PDF exports, dark/light theme toggle, keyboard-accessible controls, responsive at `1440px` and `768px`.
- **Docker Compose**:
  - [docker-compose.yml](file:///home/yusuf/Desktop/Echo_SAR/docker-compose.yml) + [packages/echo_sar_web/Dockerfile](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_web/Dockerfile): One-command startup for `api`, `worker`, `titiler` (`ghcr.io/developmentseed/titiler:0.18.5`), and `web` with `./data`, `./manifests`, and `./docs/results` mounted.
- **Screenshots**:
  - Desktop (`1440x900`): [m7_workbench_desktop.png](file:///home/yusuf/Desktop/Echo_SAR/docs/screenshots/m7_workbench_desktop.png)
  - Tablet (`768x1024`): [m7_workbench_tablet.png](file:///home/yusuf/Desktop/Echo_SAR/docs/screenshots/m7_workbench_tablet.png)

## 2. How to Run

```bash
# Local dev
.venv/bin/uvicorn echo_sar_api.main:app --port 8000
npm --prefix packages/echo_sar_web run start

# Or full stack via Docker Compose
docker compose up --build
```

## 3. Verification

- **API Contract Tests** ([tests/test_api_contract.py](file:///home/yusuf/Desktop/Echo_SAR/tests/test_api_contract.py)): `3 passed` (health, events, scenes, compare, async detect job -> SUCCEEDED -> GeoJSON/GeoTIFF/PDF exports, layer PNG, OpenAPI spec parity).
- **Full Test Suite**: `55 passed` across all M1–M7 test modules.
- **Lint, Types, & Web Build**: `ruff check .`, `ruff format --check .`, strict `mypy` across `echo_sar_core` + `echo_sar_analysis` + `echo_sar_api` (`43` files), `npm --prefix packages/echo_sar_web run build`, and `docker compose config` all passed.
