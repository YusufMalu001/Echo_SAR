"""Unit and integration tests for M16 triggers, STAC watcher, typed failure alerts, and replay."""

from __future__ import annotations

from fastapi.testclient import TestClient

from echo_sar_api.main import app
from echo_sar_core.service.pipeline import (
    AcquisitionWatcher,
    AlertCode,
    GaugeAlertTrigger,
    ManualAOITrigger,
    RainfallExceedanceTrigger,
    STACScene,
    build_email_payload,
    build_webhook_payload,
)


def test_triggers_watcher_and_typed_failure_alerts() -> None:
    """Verify all trigger types, same-orbit matching, and typed failure alerts."""
    r_none = RainfallExceedanceTrigger("ev1", (0, 0, 1, 1), observed_rain_mm=40.0, threshold_mm=100.0).evaluate()
    assert r_none is None
    r_ok = RainfallExceedanceTrigger("ev1", (0, 0, 1, 1), observed_rain_mm=130.0, threshold_mm=100.0).evaluate()
    assert r_ok is not None and r_ok.source == "rainfall_exceedance"
    g_ok = GaugeAlertTrigger("ev2", (0, 0, 1, 1), stage_m=5.5, danger_level_m=5.0).evaluate()
    assert g_ok is not None and g_ok.source == "river_gauge_alert"
    m_ok = ManualAOITrigger("ev3", (0, 0, 1, 1), "2020-01-01T00:00:00Z", "2020-01-01T12:00:00Z").evaluate()
    assert m_ok.source == "manual_aoi"

    watcher = AcquisitionWatcher()
    # 1. Rate limit alert
    pair, alerts = watcher.match_pair(r_ok, [], [], rate_limited=True)
    assert pair is None and alerts[0].code == AlertCode.RATE_LIMIT

    # 2. Partial coverage + optical fallback + missing same-orbit reference
    post = STACScene("S1_POST", "2020-01-01T06:00:00Z", "descending", 77, coverage_fraction=0.6, cloud_free_optical_available=True)
    pre_wrong = STACScene("S1_PRE_WRONG", "2019-12-20T06:00:00Z", "ascending", 12)
    pair, alerts = watcher.match_pair(r_ok, [post], [pre_wrong])
    assert pair is None
    codes = {a.code for a in alerts}
    assert AlertCode.PARTIAL_COVERAGE in codes
    assert AlertCode.OPTICAL_FALLBACK_AVAILABLE in codes
    assert AlertCode.MISSING_REFERENCE in codes

    # 3. Duplicate event alert
    pair, alerts = watcher.match_pair(r_ok, [post], [pre_wrong])
    assert pair is None and alerts[0].code == AlertCode.DUPLICATE_EVENT

    # 4. Successful match + webhook/email payloads
    pre_ok = STACScene("S1_PRE_OK", "2019-12-20T06:00:00Z", "descending", 77)
    pair, alerts = watcher.match_pair(g_ok, [post], [pre_ok])
    assert pair == (post, pre_ok)
    wh = build_webhook_payload("ev2", flooded_area_km2=12.5, confidence=0.91, alerts=alerts)
    assert wh["workbench_url"].endswith("/events/ev2")
    em = build_email_payload("ev2", flooded_area_km2=12.5, confidence=0.91)
    assert "12.50 km2" in em["subject"]


def test_api_service_trigger_and_replay_endpoints() -> None:
    """Verify FastAPI /service/trigger and /service/replay endpoints."""
    client = TestClient(app)
    res = client.post("/service/trigger", json={"event_id": "test_api_ev", "trigger_type": "rainfall", "observed_value": 150.0})
    assert res.status_code == 200
    assert res.json()["triggered"] is True

    rep = client.post("/service/replay")
    assert rep.status_code == 200
    data = rep.json()
    assert data["n_events"] == 3
    assert data["within_6h_frac"] == 1.0
