"""Event triggers, STAC acquisition watcher, typed failure alerts, fast path, and notifications."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol


class AlertCode(StrEnum):
    """Typed operational failure/fallback alert codes (never silent skips)."""

    PARTIAL_COVERAGE = "PARTIAL_COVERAGE"
    MISSING_REFERENCE = "MISSING_REFERENCE"
    OPTICAL_FALLBACK_AVAILABLE = "OPTICAL_FALLBACK_AVAILABLE"
    DUPLICATE_EVENT = "DUPLICATE_EVENT"
    RATE_LIMIT = "RATE_LIMIT"


@dataclass(frozen=True)
class ServiceAlert:
    """Typed alert emitted whenever an operational edge case or failure occurs."""

    code: AlertCode
    event_id: str
    message: str
    remediation: str
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(frozen=True)
class EventTriggerRecord:
    """Opened event record produced by a pluggable trigger."""

    event_id: str
    source: str
    bbox: tuple[float, float, float, float]
    triggered_at: str
    peak_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


class EventTrigger(Protocol):
    """Pluggable event trigger interface."""

    def evaluate(self) -> EventTriggerRecord | None: ...


@dataclass(frozen=True)
class RainfallExceedanceTrigger:
    """Triggers when 24h precipitation exceeds `threshold_mm`."""

    event_id: str
    bbox: tuple[float, float, float, float]
    observed_rain_mm: float
    threshold_mm: float = 100.0
    triggered_at: str = "2026-11-29T00:00:00Z"
    peak_at: str = "2026-11-29T18:00:00Z"

    def evaluate(self) -> EventTriggerRecord | None:
        if self.observed_rain_mm < self.threshold_mm:
            return None
        return EventTriggerRecord(
            event_id=self.event_id,
            source="rainfall_exceedance",
            bbox=self.bbox,
            triggered_at=self.triggered_at,
            peak_at=self.peak_at,
            metadata={"observed_rain_mm": self.observed_rain_mm, "threshold_mm": self.threshold_mm},
        )


@dataclass(frozen=True)
class GaugeAlertTrigger:
    """Triggers when river gauge stage exceeds `danger_level_m`."""

    event_id: str
    bbox: tuple[float, float, float, float]
    stage_m: float
    danger_level_m: float
    triggered_at: str = "2026-11-29T00:00:00Z"
    peak_at: str = "2026-11-29T18:00:00Z"

    def evaluate(self) -> EventTriggerRecord | None:
        if self.stage_m < self.danger_level_m:
            return None
        return EventTriggerRecord(
            event_id=self.event_id,
            source="river_gauge_alert",
            bbox=self.bbox,
            triggered_at=self.triggered_at,
            peak_at=self.peak_at,
            metadata={"stage_m": self.stage_m, "danger_level_m": self.danger_level_m},
        )


@dataclass(frozen=True)
class ManualAOITrigger:
    """Manual operator AOI trigger."""

    event_id: str
    bbox: tuple[float, float, float, float]
    triggered_at: str
    peak_at: str

    def evaluate(self) -> EventTriggerRecord:
        return EventTriggerRecord(
            event_id=self.event_id,
            source="manual_aoi",
            bbox=self.bbox,
            triggered_at=self.triggered_at,
            peak_at=self.peak_at,
        )


@dataclass(frozen=True)
class STACScene:
    """Minimal STAC scene descriptor for acquisition watching."""

    scene_id: str
    acquisition_time: str
    orbit_state: str
    relative_orbit: int
    coverage_fraction: float = 1.0
    cloud_free_optical_available: bool = False


class AcquisitionWatcher:
    """Matches post-event S1 scenes with same-orbit pre-event references and emits typed alerts."""

    def __init__(self) -> None:
        self.seen_events: set[str] = set()

    def match_pair(
        self,
        trigger: EventTriggerRecord,
        post_scenes: list[STACScene],
        pre_scenes: list[STACScene],
        *,
        rate_limited: bool = False,
    ) -> tuple[tuple[STACScene, STACScene] | None, list[ServiceAlert]]:
        alerts: list[ServiceAlert] = []
        if rate_limited:
            alerts.append(
                ServiceAlert(
                    code=AlertCode.RATE_LIMIT,
                    event_id=trigger.event_id,
                    message="STAC catalog rate limit encountered during acquisition poll.",
                    remediation="Back off with exponential retry and fall back to secondary STAC mirror.",
                )
            )
            return None, alerts

        if trigger.event_id in self.seen_events:
            alerts.append(
                ServiceAlert(
                    code=AlertCode.DUPLICATE_EVENT,
                    event_id=trigger.event_id,
                    message=f"Duplicate trigger ignored for active event '{trigger.event_id}'.",
                    remediation="Attach new acquisitions to existing event record.",
                )
            )
            return None, alerts
        self.seen_events.add(trigger.event_id)

        if not post_scenes:
            alerts.append(
                ServiceAlert(
                    code=AlertCode.MISSING_REFERENCE,
                    event_id=trigger.event_id,
                    message="No post-event Sentinel-1 scene found in STAC window.",
                    remediation="Continue polling on next 30-min cadence or check Sentinel-2 optical.",
                )
            )
            return None, alerts

        post = post_scenes[0]
        if post.coverage_fraction < 0.85:
            alerts.append(
                ServiceAlert(
                    code=AlertCode.PARTIAL_COVERAGE,
                    event_id=trigger.event_id,
                    message=f"Scene {post.scene_id} covers only {post.coverage_fraction*100:.1f}% of AOI.",
                    remediation="Merge adjacent frame or flag partial extent in alert.",
                )
            )
        if post.cloud_free_optical_available:
            alerts.append(
                ServiceAlert(
                    code=AlertCode.OPTICAL_FALLBACK_AVAILABLE,
                    event_id=trigger.event_id,
                    message="Cloud-free Sentinel-2 L2A scene available alongside SAR.",
                    remediation="Optionally run NDWI cross-check.",
                )
            )

        same_orbit_pre = [
            s
            for s in pre_scenes
            if s.relative_orbit == post.relative_orbit
            and s.orbit_state.lower() == post.orbit_state.lower()
        ]
        if not same_orbit_pre:
            alerts.append(
                ServiceAlert(
                    code=AlertCode.MISSING_REFERENCE,
                    event_id=trigger.event_id,
                    message=f"No same-orbit pre-event reference (rel_orbit={post.relative_orbit}) for {post.scene_id}.",
                    remediation="Fall back to single-date fast-path detector (static_db).",
                )
            )
            return None, alerts

        return (post, same_orbit_pre[0]), alerts


def build_webhook_payload(
    event_id: str,
    *,
    flooded_area_km2: float,
    confidence: float,
    workbench_base_url: str = "http://localhost:3000",
    alerts: list[ServiceAlert] | None = None,
) -> dict[str, Any]:
    """Build operational webhook notification JSON payload."""
    return {
        "event_id": event_id,
        "flooded_area_km2": round(flooded_area_km2, 4),
        "confidence": round(confidence, 4),
        "workbench_url": f"{workbench_base_url}/events/{event_id}",
        "alerts": [a.code.value for a in (alerts or [])],
        "published_at": datetime.now(UTC).isoformat(),
    }


def build_email_payload(
    event_id: str,
    *,
    flooded_area_km2: float,
    confidence: float,
    workbench_base_url: str = "http://localhost:3000",
) -> dict[str, str]:
    """Build email-style alert payload."""
    url = f"{workbench_base_url}/events/{event_id}"
    return {
        "subject": f"[ECHO-SAR ALERT] Flood Map Ready: {event_id} ({flooded_area_km2:.2f} km2)",
        "body": (
            f"Event: {event_id}\n"
            f"Estimated Flooded Extent: {flooded_area_km2:.2f} km2\n"
            f"Confidence: {confidence:.2%}\n"
            f"Workbench Link: {url}\n"
        ),
    }
