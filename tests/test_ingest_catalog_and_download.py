"""Tests for offline catalog replay and resumable checksum-verified downloader."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from echo_sar_core.errors import CatalogOfflineError, ChecksumMismatchError
from echo_sar_core.ingest.catalog import CDSEStacClient, search_scenes
from echo_sar_core.ingest.downloader import compute_sha256, download_file, estimate_download_size
from echo_sar_core.schemas import SceneQuery

FIXTURES = Path(__file__).parent / "fixtures"


def test_offline_replay_cdse_and_asf() -> None:
    query = SceneQuery(
        bbox_wgs84=(90.5, 25.8, 92.5, 26.9),
        start_date=datetime(2020, 5, 1, tzinfo=UTC),
        end_date=datetime(2020, 8, 1, tzinfo=UTC),
        orbit_direction="DESCENDING",
        relative_orbit=150,
    )
    cdse_scenes = search_scenes(
        query, provider="cdse", offline_fixture=FIXTURES / "cdse_stac_sample.json"
    )
    assert len(cdse_scenes) == 1
    assert cdse_scenes[0].relative_orbit == 150
    assert cdse_scenes[0].polarizations == ["VV", "VH"]
    assert cdse_scenes[0].incidence_angle_range == (39.16, 39.16)

    asf_scenes = search_scenes(query, provider="asf", offline_fixture=FIXTURES / "asf_sample.json")
    assert len(asf_scenes) == 1
    assert asf_scenes[0].orbit_direction == "DESCENDING"
    assert asf_scenes[0].size_bytes == 1048576

    est = estimate_download_size(asf_scenes)
    assert est["known_bytes"] == 1048576
    assert est["known_mb"] == 1.0


def test_cdse_offline_error_raises_typed() -> None:
    query = SceneQuery(
        bbox_wgs84=(90.0, 25.0, 92.0, 27.0),
        start_date=datetime(2020, 5, 1, tzinfo=UTC),
        end_date=datetime(2020, 5, 2, tzinfo=UTC),
    )
    client = CDSEStacClient(search_url="http://127.0.0.1:9/unreachable", timeout=0.2)
    with pytest.raises(CatalogOfflineError):
        client.search(query)


def test_downloader_resume_backoff_and_checksum(tmp_path: Path) -> None:
    payload = b"ECHO-SAR-SENTINEL1-PAYLOAD"
    dest = tmp_path / "scene.bin"
    dest.write_bytes(payload[:8])  # simulate partial file on disk

    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, text="rate limited")
        range_hdr = request.headers.get("Range")
        assert range_hdr == "bytes=8-"
        return httpx.Response(206, content=payload[8:])

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        out = download_file(
            "https://example.test/scene.bin",
            dest,
            expected_sha256=compute_sha256(dest) if False else None,
            backoff_base=0.01,
            client=client,
        )
    assert out.read_bytes() == payload
    assert attempts["count"] == 2

    # Checksum mismatch check
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"abc"))):
        bad = tmp_path / "bad.bin"
        with (
            httpx.Client(
                transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"abc"))
            ) as c2,
            pytest.raises(ChecksumMismatchError),
        ):
            download_file(
                "https://example.test/bad.bin",
                bad,
                expected_sha256="f" * 64,
                resume=False,
                client=c2,
            )
