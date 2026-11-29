"""FastAPI backend for ECHO-SAR exposing events, jobs, SSE, tiles, metrics, and exports."""

from __future__ import annotations

import asyncio
import io
import json
import os
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field

from echo_sar_api.db import JobStore, submit_background_job
from echo_sar_api.exports import mask_cog_to_geojson, render_job_pdf_report
from echo_sar_core import __version__ as core_version
from echo_sar_core.detect.cross_app import run_cross_app_burn_scar_demo
from echo_sar_core.detect.detectors import DetectorConfig, DetectorMethod
from echo_sar_core.detect.runner import run_detector
from echo_sar_core.ingest.manifest import load_manifest
from echo_sar_core.maritime.cfar import (
    ca_cfar,
    cluster_ship_detections,
    generate_synthetic_maritime_scene,
    two_param_cfar,
)
from echo_sar_core.preprocess import FromScratchNumpyPreprocessor
from echo_sar_core.speckle import SpeckleMethod, apply_speckle_filter, db_to_linear, linear_to_db

DATA_DIR = Path(os.getenv("ECHO_SAR_DATA_DIR", "data"))
MANIFESTS_DIR = Path(os.getenv("ECHO_SAR_MANIFESTS_DIR", "manifests"))
RESULTS_DIR = Path(os.getenv("ECHO_SAR_RESULTS_DIR", "docs/results"))
JOBS_DB = Path(os.getenv("ECHO_SAR_JOBS_DB", "data/echo_sar_jobs.db"))
API_TOKEN = os.getenv("ECHO_SAR_API_TOKEN", "echo-sar-local-dev")

app = FastAPI(
    title="ECHO-SAR API",
    version=core_version,
    description="Reproducible Sentinel-1 SAR geospatial analytics and flood mapping API.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = JobStore(JOBS_DB)


def require_token(authorization: str | None = Header(default=None)) -> None:
    """Simple bearer token check for mutating endpoints (local dev friendly)."""
    if not API_TOKEN:
        return
    if authorization and authorization == f"Bearer {API_TOKEN}":
        return
    # Allow local UI requests when ECHO_SAR_AUTH_OPTIONAL=1 (default in local dev)
    if os.getenv("ECHO_SAR_AUTH_OPTIONAL", "1") == "1":
        return
    raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")


class PreprocessJobRequest(BaseModel):
    event_name: str
    speckle_filter: SpeckleMethod = "refined_lee"
    window_size: int = Field(default=5, ge=3, le=15)


class DetectJobRequest(BaseModel):
    event_name: str
    method: DetectorMethod = "hsba"
    vh_thresh_db: float = -20.5
    morph_kernel_size: int = 3
    min_mapping_unit_px: int = 9


class CompareRequest(BaseModel):
    methods: list[DetectorMethod] = Field(min_length=1, max_length=4)


def _event_s1_path(event_name: str) -> Path:
    mpath = MANIFESTS_DIR / f"{event_name}.json"
    if not mpath.exists():
        raise HTTPException(status_code=404, detail=f"Manifest not found for event {event_name}")
    manifest = load_manifest(mpath)
    s1_assets = [a for a in manifest.assets if a.role == "s1_hand"]
    if not s1_assets:
        raise HTTPException(status_code=404, detail=f"No s1_hand asset in {event_name}")
    return DATA_DIR / s1_assets[0].local_path


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "core_version": core_version}


@app.get("/events")
def list_events() -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not MANIFESTS_DIR.exists():
        return events
    for p in sorted(MANIFESTS_DIR.glob("*.json")):
        m = load_manifest(p)
        events.append(
            {
                "event_name": m.event_name,
                "retrieval_date": m.retrieval_date.isoformat(),
                "n_assets": len(m.assets),
                "synthetic_fallback": m.synthetic_fallback,
            }
        )
    return events


@app.get("/events/{event_name}/scenes")
def get_event_scenes(event_name: str) -> dict[str, Any]:
    mpath = MANIFESTS_DIR / f"{event_name}.json"
    if not mpath.exists():
        raise HTTPException(status_code=404, detail=f"Event {event_name} not found")
    m = load_manifest(mpath)
    s1_p = _event_s1_path(event_name)
    bounds: list[float] = [0.0, 0.0, 1.0, 1.0]
    shape: list[int] = [2, 512, 512]
    crs = "EPSG:4326"
    if s1_p.exists():
        with rasterio.open(s1_p) as src:
            bounds = [float(x) for x in src.bounds]
            shape = [src.count, src.height, src.width]
            crs = str(src.crs)
    return {
        "event_name": m.event_name,
        "crs": crs,
        "bounds": bounds,
        "shape": shape,
        "assets": [a.model_dump(mode="json") for a in m.assets],
    }


def _run_preprocess_worker(job_id: str, req: PreprocessJobRequest) -> None:
    try:
        store.update_job(job_id, status="RUNNING", progress=25)
        s1_path = _event_s1_path(req.event_name)
        out_dir = DATA_DIR / "processed" / "api_jobs" / job_id
        scene = FromScratchNumpyPreprocessor().process(
            s1_path,
            out_dir,
            speckle_filter=req.speckle_filter,
            window_size=req.window_size,
        )
        store.update_job(
            job_id, status="SUCCEEDED", progress=100, result=scene.model_dump(mode="json")
        )
    except Exception as exc:
        store.update_job(job_id, status="FAILED", progress=100, error=str(exc))


def _run_detect_worker(job_id: str, req: DetectJobRequest) -> None:
    try:
        store.update_job(job_id, status="RUNNING", progress=25)
        s1_path = _event_s1_path(req.event_name)
        out_dir = DATA_DIR / "processed" / "api_jobs" / job_id
        cfg = DetectorConfig(
            method=req.method,
            vh_thresh_db=req.vh_thresh_db,
            morph_kernel_size=req.morph_kernel_size,
            min_mapping_unit_px=req.min_mapping_unit_px,
        )
        res = run_detector(cfg, s1_path, out_dir)
        store.update_job(
            job_id, status="SUCCEEDED", progress=100, result=res.model_dump(mode="json")
        )
    except Exception as exc:
        store.update_job(job_id, status="FAILED", progress=100, error=str(exc))


@app.post("/jobs/preprocess", status_code=202, dependencies=[Depends(require_token)])
def submit_preprocess(req: PreprocessJobRequest) -> dict[str, Any]:
    job = store.create_job("preprocess", req.model_dump(mode="json"))
    submit_background_job(_run_preprocess_worker, job["job_id"], req)
    return job


@app.post("/jobs/detect", status_code=202, dependencies=[Depends(require_token)])
def submit_detect(req: DetectJobRequest) -> dict[str, Any]:
    job = store.create_job("detect", req.model_dump(mode="json"))
    submit_background_job(_run_detect_worker, job["job_id"], req)
    return job


@app.get("/jobs")
def list_jobs(limit: int = Query(default=25, ge=1, le=200)) -> list[dict[str, Any]]:
    return store.list_jobs(limit=limit)


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return job


@app.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    """Server-Sent Events (SSE) stream for job progress."""
    if store.get_job(job_id) is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    async def _gen() -> AsyncGenerator[str, None]:
        for _ in range(60):
            j = store.get_job(job_id)
            if j is None:
                break
            yield f"data: {json.dumps(j)}\n\n"
            if j["status"] in ("SUCCEEDED", "FAILED"):
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(_gen(), media_type="text/event-stream")


@app.get("/results")
def get_results() -> dict[str, Any]:
    m6_json = RESULTS_DIR / "m6_summary.json"
    if m6_json.exists():
        return json.loads(m6_json.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    return {"status": "no_results_yet"}


@app.get("/metrics")
def get_metrics() -> list[dict[str, Any]]:
    pq = RESULTS_DIR / "m5_results.parquet"
    if not pq.exists():
        return []
    df = pd.read_parquet(pq)
    return df.to_dict(orient="records")  # type: ignore[no-any-return]


@app.post("/compare")
def compare_methods(req: CompareRequest) -> list[dict[str, Any]]:
    pq = RESULTS_DIR / "m5_results.parquet"
    if not pq.exists():
        return [{"method": m, "iou": None, "f1": None} for m in req.methods]
    df = pd.read_parquet(pq)
    out: list[dict[str, Any]] = []
    for m in req.methods:
        sub = df[df["method"] == m]
        if sub.empty:
            out.append({"method": m, "n_scenes": 0, "iou_mean": None, "f1_mean": None})
        else:
            out.append(
                {
                    "method": m,
                    "n_scenes": int(len(sub)),
                    "iou_mean": round(float(sub["iou"].mean()), 4),
                    "f1_mean": round(float(sub["f1"].mean()), 4),
                    "boundary_f1_mean": round(float(sub["boundary_f1"].mean()), 4),
                }
            )
    return out


@app.get("/exports/{job_id}/geojson")
def export_geojson(job_id: str) -> JSONResponse:
    job = store.get_job(job_id)
    if job is None or not job.get("result") or not job["result"].get("mask_cog_path"):
        raise HTTPException(status_code=404, detail="Completed detection job with mask not found")
    fc = mask_cog_to_geojson(Path(job["result"]["mask_cog_path"]))
    return JSONResponse(content=fc)


@app.get("/exports/{job_id}/geotiff")
def export_geotiff(job_id: str) -> FileResponse:
    job = store.get_job(job_id)
    if job is None or not job.get("result") or not job["result"].get("mask_cog_path"):
        raise HTTPException(status_code=404, detail="Completed detection job with mask not found")
    p = Path(job["result"]["mask_cog_path"])
    return FileResponse(path=p, media_type="image/tiff", filename=p.name)


@app.get("/exports/{job_id}/pdf")
def export_pdf(job_id: str) -> FileResponse:
    job = store.get_job(job_id)
    if job is None or not job.get("result"):
        raise HTTPException(status_code=404, detail="Completed job not found")
    pdf_path = DATA_DIR / "processed" / "api_jobs" / job_id / f"{job_id}_report.pdf"
    render_job_pdf_report(job, pdf_path)
    return FileResponse(path=pdf_path, media_type="application/pdf", filename=pdf_path.name)


@app.get("/layers/{event_name}/{layer}.png")
def render_layer_png(
    event_name: str,
    layer: str,
    speckle_filter: SpeckleMethod = "none",
    window_size: int = Query(default=5, ge=3, le=11),
) -> Response:
    """Render an event SAR/mask layer as PNG for MapLibre GL overlay."""
    s1_p = _event_s1_path(event_name)
    with rasterio.open(s1_p) as src:
        vv = src.read(1).astype(np.float32)
        vh = src.read(2).astype(np.float32)

    if layer == "vv":
        arr = vv
    elif layer == "vh_vv":
        arr = vh - vv
    else:
        arr = vh

    if speckle_filter != "none":
        lin = db_to_linear(np.nan_to_num(arr, nan=-35.0))
        arr = linear_to_db(
            apply_speckle_filter(lin, method=speckle_filter, window_size=window_size)
        )

    lo, hi = (-28.0, -5.0) if layer != "vh_vv" else (-15.0, 5.0)
    norm = np.clip((np.nan_to_num(arr, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    img_u8 = (norm * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_u8, mode="L").save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.post("/maritime/detect")
def maritime_detect(
    method: str = Query(default="two_param_cfar"),
    sea_state_roughness: float = Query(default=1.0, ge=0.2, le=5.0),
) -> dict[str, Any]:
    """Feature-flagged maritime CFAR ship detection endpoint (SYNTHETIC demo scene)."""
    if os.getenv("ECHO_SAR_FEATURE_MARITIME", "1") != "1":
        raise HTTPException(status_code=404, detail="Maritime feature flag disabled")
    scene = generate_synthetic_maritime_scene(sea_state_roughness=sea_state_roughness, seed=42)
    if method == "ca_cfar":
        det, score = ca_cfar(scene["intensity"], scene["land_mask"])
    else:
        det, score = two_param_cfar(scene["intensity"], scene["land_mask"])
    ships = cluster_ship_detections(det, score)
    return {
        "synthetic": True,
        "method": method,
        "n_ships_detected": len(ships),
        "ships": [
            {"cy": s.centroid_y, "cx": s.centroid_x, "area_px": s.area_px, "peak": s.peak_score}
            for s in ships
        ],
    }


@app.post("/cross-app/detect")
def cross_app_detect() -> dict[str, Any]:
    """Feature-flagged cross-application burn-scar change detection endpoint."""
    if os.getenv("ECHO_SAR_FEATURE_CROSS_APP", "1") != "1":
        raise HTTPException(status_code=404, detail="Cross-app feature flag disabled")
    return {"synthetic": True, **run_cross_app_burn_scar_demo(seed=42)}


class TriggerRequest(BaseModel):
    event_id: str
    trigger_type: str = "rainfall"
    observed_value: float = 120.0
    threshold: float = 100.0
    bbox: tuple[float, float, float, float] = (92.49, 26.17, 92.54, 26.22)


@app.post("/service/trigger")
def service_trigger(req: TriggerRequest) -> dict[str, Any]:
    """Evaluate a pluggable flood trigger and return opened event record or non-trigger status."""
    from echo_sar_core.service.pipeline import GaugeAlertTrigger, ManualAOITrigger, RainfallExceedanceTrigger

    if req.trigger_type == "gauge":
        rec = GaugeAlertTrigger(
            event_id=req.event_id, bbox=req.bbox, stage_m=req.observed_value, danger_level_m=req.threshold
        ).evaluate()
    elif req.trigger_type == "manual":
        rec = ManualAOITrigger(
            event_id=req.event_id,
            bbox=req.bbox,
            triggered_at="2026-11-29T00:00:00Z",
            peak_at="2026-11-29T18:00:00Z",
        ).evaluate()
    else:
        rec = RainfallExceedanceTrigger(
            event_id=req.event_id, bbox=req.bbox, observed_rain_mm=req.observed_value, threshold_mm=req.threshold
        ).evaluate()
    if rec is None:
        return {"triggered": False, "event_id": req.event_id}
    return {"triggered": True, "event_id": rec.event_id, "source": rec.source, "bbox": list(rec.bbox)}


@app.post("/service/replay")
def service_replay() -> dict[str, Any]:
    """Run the 3-event historic replay harness through the fast path."""
    from echo_sar_analysis.m16.replay import run_replay_harness

    return run_replay_harness(data_dir=DATA_DIR)
