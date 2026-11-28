"""Catalog clients for CDSE STAC and ASF Search with offline fixture replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import asf_search as asf
import httpx
from shapely.geometry import shape

from echo_sar_core.errors import CatalogOfflineError
from echo_sar_core.ingest.metadata import extract_from_asf_props, extract_from_cdse_item
from echo_sar_core.schemas import SceneMetadata, SceneQuery

CDSE_STAC_SEARCH_URL = "https://stac.dataspace.copernicus.eu/v1/search"


def _query_bbox(query: SceneQuery) -> tuple[float, float, float, float] | None:
    if query.bbox_wgs84 is not None:
        return query.bbox_wgs84
    if query.aoi_geojson is not None:
        geom = shape(query.aoi_geojson)
        b = geom.bounds
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    return None


class CDSEStacClient:
    """Copernicus Data Space Ecosystem (CDSE) STAC API client."""

    def __init__(
        self,
        search_url: str = CDSE_STAC_SEARCH_URL,
        offline_fixture: Path | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.search_url = search_url
        self.offline_fixture = offline_fixture
        self.timeout = timeout

    def search(self, query: SceneQuery) -> list[SceneMetadata]:
        """Search Sentinel-1 scenes via CDSE STAC or replay an offline JSON fixture."""
        if self.offline_fixture is not None:
            payload = json.loads(self.offline_fixture.read_text(encoding="utf-8"))
            items = [extract_from_cdse_item(f) for f in payload.get("features", [])]
            return self._filter_items(items, query)

        collection = "sentinel-1-grd" if query.product_type == "GRD" else "sentinel-1-slc"
        dt_range = f"{query.start_date.isoformat()}/{query.end_date.isoformat()}"
        body: dict[str, Any] = {
            "collections": [collection],
            "datetime": dt_range,
            "limit": query.max_results,
        }
        bbox = _query_bbox(query)
        if bbox is not None:
            body["bbox"] = list(bbox)

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(self.search_url, json=body)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise CatalogOfflineError(
                f"CDSE STAC search failed: {exc}",
                remediation=(
                    "Verify network connectivity or pass --offline-fixture with cached STAC JSON."
                ),
            ) from exc

        items = [extract_from_cdse_item(f) for f in data.get("features", [])]
        return self._filter_items(items, query)

    @staticmethod
    def _filter_items(items: list[SceneMetadata], query: SceneQuery) -> list[SceneMetadata]:
        filtered: list[SceneMetadata] = []
        for item in items:
            if query.orbit_direction and item.orbit_direction != query.orbit_direction:
                continue
            if query.relative_orbit is not None and item.relative_orbit != query.relative_orbit:
                continue
            if query.polarization and query.polarization not in item.polarizations:
                continue
            filtered.append(item)
        return filtered[: query.max_results]


class ASFCatalogClient:
    """Alaska Satellite Facility (ASF) catalog client using asf_search."""

    def __init__(self, offline_fixture: Path | None = None) -> None:
        self.offline_fixture = offline_fixture

    def search(self, query: SceneQuery) -> list[SceneMetadata]:
        """Search Sentinel-1 scenes via asf_search or replay an offline JSON fixture."""
        if self.offline_fixture is not None:
            raw = json.loads(self.offline_fixture.read_text(encoding="utf-8"))
            features = raw.get("features", []) if isinstance(raw, dict) else raw
            items: list[SceneMetadata] = []
            for feat in features:
                props = feat.get("properties", feat)
                geom = feat.get("geometry")
                bbox = (-180.0, -90.0, 180.0, 90.0)
                if geom is not None:
                    b = shape(geom).bounds
                    bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                items.append(extract_from_asf_props(props, bbox_wgs84=bbox))
            return items[: query.max_results]

        query_bbox = _query_bbox(query)
        kwargs: dict[str, Any] = {
            "platform": asf.PLATFORM.SENTINEL1,
            "processingLevel": "GRD_HD" if query.product_type == "GRD" else "SLC",
            "start": query.start_date.isoformat(),
            "end": query.end_date.isoformat(),
            "maxResults": query.max_results,
        }
        if query_bbox is not None:
            kwargs["intersectsWith"] = (
                f"POLYGON(({query_bbox[0]} {query_bbox[1]}, {query_bbox[2]} {query_bbox[1]}, "
                f"{query_bbox[2]} {query_bbox[3]}, {query_bbox[0]} {query_bbox[3]}, "
                f"{query_bbox[0]} {query_bbox[1]}))"
            )
        if query.orbit_direction is not None:
            kwargs["flightDirection"] = query.orbit_direction
        if query.relative_orbit is not None:
            kwargs["relativeOrbit"] = query.relative_orbit

        try:
            results = asf.search(**kwargs)
        except Exception as exc:
            raise CatalogOfflineError(
                f"ASF catalog search failed: {exc}",
                remediation="Check network/ASF status or supply --offline-fixture JSON.",
            ) from exc

        out: list[SceneMetadata] = []
        for product in results:
            b = shape(product.geometry).bounds if product.geometry else (-180.0, -90.0, 180.0, 90.0)
            out.append(
                extract_from_asf_props(
                    product.properties,
                    bbox_wgs84=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                )
            )
        return out[: query.max_results]


def search_scenes(
    query: SceneQuery,
    provider: Literal["cdse", "asf"] = "cdse",
    offline_fixture: Path | None = None,
) -> list[SceneMetadata]:
    """Unified entrypoint to query Sentinel-1 scenes from CDSE or ASF."""
    if provider == "cdse":
        return CDSEStacClient(offline_fixture=offline_fixture).search(query)
    return ASFCatalogClient(offline_fixture=offline_fixture).search(query)
