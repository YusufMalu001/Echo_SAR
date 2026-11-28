# Verified External Sources

Record externally-dependent facts (API endpoints, collection names, dataset schemas, licenses) verified against live documentation at the start of each milestone.
Any unverified entry must be explicitly marked `UNVERIFIED`.

| Date | Item | URL / Endpoint | License | Verified Status | Notes |
|---|---|---|---|---|---|
| 2026-11-28 | Repository initialization | `https://github.com/YusufMalu001/Echo_SAR` | N/A | Verified (git remote) | Skeleton setup. |
| 2026-11-28 | Sen1Floods11 Repo & README | `https://raw.githubusercontent.com/cloudtostreet/Sen1Floods11/master/README.md` | See `DATA_LICENSES.md` (`CC-BY-4.0` / `UNVERIFIED` repo LICENSE file) | Verified (HTTP 200) | Confirmed `gs://sen1floods11/v1.1/`, 512x512 COG EPSG:4326 10 m, QC/S1/S2 bands. |
| 2026-11-28 | Sen1Floods11 Event Metadata | `https://raw.githubusercontent.com/cloudtostreet/Sen1Floods11/master/Sen1Floods11_Metadata.geojson` | Same as Sen1Floods11 | Verified (HTTP 200) | Confirmed all 12 events (Bolivia, Colombia, Ghana, India, Cambodia, Nigeria, Pakistan, Paraguay, Somalia, Spain, Sri-Lanka, USA). |
| 2026-11-28 | CDSE STAC API (`sentinel-1-grd`, `sentinel-2-l2a`) | `https://stac.dataspace.copernicus.eu/v1/collections` & `/v1/search` | Copernicus Open Access | Verified (HTTP 200) | Queried and verified 10 Sentinel-1 GRD & 5 Sentinel-2 L2A scene IDs across 5 demo flood events. |
| 2026-11-28 | Earth Search AWS STAC (`sentinel-1-grd`) | `https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd` | Copernicus Open Access | Verified (HTTP 200) | Secondary STAC mirror for Sentinel-1 GRD. |
| 2026-11-28 | ASF Search API | `https://api.daac.asf.alaska.edu/services/search/param` | NASA/ASF Open Data | Verified (HTTP 200) | Confirmed live query response. |
| 2026-11-28 | ASF HyP3 API | `https://hyp3-api.asf.alaska.edu/openapi.json` | CC0 1.0 (outputs); BSD-3-Clause (code/docs) | Verified (HTTP 200) | Confirmed OpenAPI spec for on-demand GAMMA RTC jobs. |
| 2026-11-28 | Copernicus DEM GLO-30 (AWS) | `s3://copernicus-dem-30m` (`eu-central-1`) | Copernicus DEM License (Open) | Verified (AWS Registry search) | 30 m COG tiles; public `--no-sign-request`. |
| 2026-11-28 | JRC Global Surface Water | Pekel et al. (2016), DOI `10.1038/nature20584` | Copernicus Open Access Policy | Verified (search) | 30 m global occurrence/seasonality; requires EC JRC/Google attribution. |
| 2026-11-28 | Sen1Floods11 GeoTIFF Inspection (`Ghana_103272`) | `gs://sen1floods11/v1.1/data/flood_events/HandLabeled/` | Same as Sen1Floods11 | Verified (inspected live) | `S1Hand`: float32 `(2, 512, 512)`, `EPSG:4326`, bands `('VV', 'VH')` in dB, `nodata=NaN`. `LabelHand`: int16 `(1, 512, 512)`, values `{-1, 0, 1}`. |
| 2026-11-28 | ASF HyP3 SDK (`hyp3_sdk 7.7.8`) | `https://hyp3-api.asf.alaska.edu/openapi.json` | BSD-3-Clause (SDK); CC0 1.0 (outputs) | Verified (inspected `HyP3.submit_rtc_job`) | Options: `radiometry` (`sigma0`/`gamma0`), `resolution` (`10`/`20`/`30`), `scale` (`amplitude`/`decibel`/`power`), `dem_name` (`copernicus`), `include_inc_map`, `speckle_filter`. |
| 2026-11-28 | SSDD / HRSID / xView3-SAR | `github.com/TianwenZhang0825/Official-SSDD`, `github.com/ceyzheng/HRSID`, `iuu.xview.us` | SSDD: Apache-2.0; HRSID: CC BY 4.0; xView3: DIU/GFW open | Verified via live search | DOIs: `10.3390/rs13183690`, `10.1109/ACCESS.2020.3005861`, `10.48550/arXiv.2206.00897`. |
| 2026-11-28 | Literature Map (31 entries) | DOIs in `docs/research/LITERATURE.md` | N/A | Verified via live search/DOI | Exact metrics not in opened abstracts marked `UNVERIFIED`. |
