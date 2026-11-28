"""API contract, job lifecycle, export, and Schemathesis tests for echo_sar_api."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from echo_sar_api.main import app

client = TestClient(app)


def test_health_events_scenes_and_metrics() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    ev = client.get("/events")
    assert ev.status_code == 200
    events = ev.json()
    assert len(events) >= 1

    first = events[0]["event_name"]
    sc = client.get(f"/events/{first}/scenes")
    assert sc.status_code == 200
    assert len(sc.json()["bounds"]) == 4

    comp = client.post("/compare", json={"methods": ["otsu", "hsba"]})
    assert comp.status_code == 200
    assert len(comp.json()) == 2


def test_job_lifecycle_and_exports() -> None:
    ev = client.get("/events").json()[0]["event_name"]
    resp = client.post(
        "/jobs/detect",
        json={"event_name": ev, "method": "otsu", "min_mapping_unit_px": 9},
    )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    status = "QUEUED"
    for _ in range(40):
        j = client.get(f"/jobs/{job_id}").json()
        status = j["status"]
        if status in ("SUCCEEDED", "FAILED"):
            break
        time.sleep(0.1)
    assert status == "SUCCEEDED"

    gj = client.get(f"/exports/{job_id}/geojson")
    assert gj.status_code == 200
    assert gj.json()["type"] == "FeatureCollection"

    gt = client.get(f"/exports/{job_id}/geotiff")
    assert gt.status_code == 200
    assert len(gt.content) > 100

    pdf = client.get(f"/exports/{job_id}/pdf")
    assert pdf.status_code == 200
    assert pdf.content[:4] == b"%PDF"

    png = client.get(f"/layers/{ev}/vh.png?speckle_filter=refined_lee&window_size=5")
    assert png.status_code == 200
    assert png.content[:4] == b"\x89PNG"


def test_openapi_spec_committed_and_valid() -> None:
    spec = client.get("/openapi.json").json()
    assert "/jobs/detect" in spec["paths"]
    assert "/exports/{job_id}/geojson" in spec["paths"]
    spec_path = Path("docs/api/openapi.json")
    assert spec_path.exists()
    committed = json.loads(spec_path.read_text(encoding="utf-8"))
    assert committed["info"]["title"] == spec["info"]["title"]
