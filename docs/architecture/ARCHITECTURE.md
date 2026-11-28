# ECHO-SAR System Architecture

ECHO-SAR is a modular, CLI-first, reproducible SAR analytics monorepo. All scientific algorithms live in `echo_sar_core` and execute headlessly without UI or network access when given cached data.

---

## 1. Data Flow

```mermaid
flowchart LR
    A["External Sources<br/>(CDSE STAC, ASF/HyP3, Sen1Floods11, CopDEM, JRC GSW)"] -->|"echo-sar ingest (DVC manifest)"| B["Raw / Cached Data<br/>(data/raw/ + .dvc)"]
    B -->|"Calibrate, Speckle Filter, RTC/Reproject"| C["ProcessedScene<br/>(COG + Zarr datacube)"]
    C -->|"Threshold / HSBA / Change / U-Net + HAND/GSW"| D["ChangeResult<br/>(Mask COG + Probability + Uncertainty)"]
    D -->|"Evaluate vs QC / S2 Optical"| E["ValidationReport<br/>(metrics.json + Parquet + Figures)"]
    E -->|"FastAPI Read-Only / Job Runner"| F["echo_sar_api -> echo_sar_web"]
```

---

## 2. Package Boundaries

```mermaid
flowchart TD
    WEB["echo_sar_web (Next.js)<br/>Map viewer, experiment explorer"] -->|"HTTP/JSON + COG tiles"| API["echo_sar_api (FastAPI)<br/>Job submission, artifact serving"]
    API -->|"Invokes"| ANALYSIS["echo_sar_analysis<br/>Experiment runner, bootstrap CI, Wilcoxon, plots"]
    API -->|"Reads schemas"| CORE["echo_sar_core<br/>Preprocessing, speckle, HSBA, change, HAND, CLI"]
    ANALYSIS -->|"Imports algorithms & schemas"| CORE
```

- **`echo_sar_core`**: Pure scientific algorithms, Pydantic data contracts, raster/Zarr I/O, and Typer CLI (`echo-sar`). Strict `mypy`, `>=85%` test coverage, zero web/UI dependencies.
- **`echo_sar_analysis`**: YAML experiment runner, LOEO cross-validation, scene-level bootstrap 95% CI, paired Wilcoxon tests, failure-case figure generation.
- **`echo_sar_api`**: FastAPI service exposing read-only experiment results, COG/GeoJSON overlays, and asynchronous job dispatch.
- **`echo_sar_web`**: Next.js UI consuming `echo_sar_api`.

---

## 3. Data Contracts (Pydantic Schemas)

All inter-package payloads will be defined in `echo_sar_core.schemas` (to be implemented in M1):

```python
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class SceneManifest(BaseModel):
    scene_id: str
    provider: Literal["cdse_stac", "asf_hyp3", "sen1floods11", "synthetic"]
    sensor: Literal["S1_IW_GRD", "S1_RTC", "S2_L2A", "DEM_GLO30", "JRC_GSW"]
    acquisition_time: datetime
    bbox_wgs84: tuple[float, float, float, float]  # minx, miny, maxx, maxy
    crs: str = "EPSG:4326"
    polarizations: list[str] = Field(default_factory=list)
    orbit_direction: Literal["ASCENDING", "DESCENDING", "UNKNOWN"] = "UNKNOWN"
    local_paths: dict[str, str]  # band/asset -> relative path under data/
    sha256: dict[str, str]  # band/asset -> hex digest


class ProcessedScene(BaseModel):
    manifest_id: str
    preprocessing_path: Literal["sen1floods11_default", "hyp3_rtc", "snap_rtc", "core_sigma0"]
    speckle_filter: str
    window_size: int
    crs: str
    resolution_m: float
    bands: list[str]
    cog_path: str
    zarr_group: str | None = None
    enl_estimate: float | None = None


class ChangeResult(BaseModel):
    result_id: str
    post_scene_id: str
    pre_scene_id: str | None = None
    method: str  # e.g., "hsba_ki", "log_ratio_gg", "unet_small"
    hand_threshold_m: float | None = None
    jrc_gsw_masked: bool = False
    mask_cog_path: str
    probability_cog_path: str | None = None
    conformal_alpha: float | None = None
    flooded_area_km2: float
    runtime_seconds: float


class ValidationReport(BaseModel):
    experiment_id: str
    git_sha: str
    manifest_hash: str
    n_scenes: int
    metrics: dict[str, float]  # iou, f1, precision, recall, kappa, boundary_f1, area_err_pct
    bootstrap_ci_95: dict[str, tuple[float, float]]
    wilcoxon_pvalues: dict[str, float] = Field(default_factory=dict)
    synthetic_fallback_used: bool = False
```

---

## 4. Storage Layout (COG + Zarr + Parquet)

- **Cloud-Optimized GeoTIFF (COG)**: All single-date rasters, binary flood masks, HAND layers, and probability maps (`DEFLATE` compression, `512x512` internal tiling, overviews) for fast windowed reads and web tile serving.
- **Zarr**: Multi-temporal Sentinel-1 backscatter stacks (`(time, band, y, x)` chunked `1 x 1 x 512 x 512`) for E2/E7 time-series filtering and Z-score baselines.
- **Parquet**: Per-chip/per-scene metric tables (`experiments/<id>/<timestamp>/scene_metrics.parquet`) for fast statistical aggregation, bootstrap CI, and LOEO slicing.
- **DVC**: Raw downloads and precomputed auxiliary tiles under `data/` are tracked via `.dvc` pointer files.

---

## 5. Job Model & API Surface

```mermaid
stateDiagram-v2
    [*] --> QUEUED
    QUEUED --> RUNNING: Worker picks job
    RUNNING --> SUCCEEDED: Writes ChangeResult + metrics
    RUNNING --> FAILED: Logs error + traceback
```

- **CLI-first execution**: `echo-sar run --config configs/e1.yaml` runs synchronously in-process.
- **API Surface (`echo_sar_api`, FastAPI)**:
  - `GET /health` — service + core version status
  - `GET /experiments` — list completed experiment runs & `metrics.json` summaries
  - `GET /experiments/{id}/{timestamp}` — full `ValidationReport` + figure URLs
  - `POST /jobs` — submit async flood-detection job (`SceneManifest` + algorithm config) -> `202 Accepted` with `job_id`
  - `GET /jobs/{job_id}` — poll job state (`QUEUED | RUNNING | SUCCEEDED | FAILED`) and result artifact paths
  - `GET /tiles/{z}/{x}/{y}.png` — COG tile endpoint for `echo_sar_web` map overlay
