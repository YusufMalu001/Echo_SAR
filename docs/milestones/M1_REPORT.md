# Milestone M1 Report — Ingestion, Metadata, Validation, & Manifests

**Date**: 2026-11-28  
**Milestone**: M1

---

## 1. What Was Built

- **Typed Contracts & Error Hierarchy**:
  - [schemas.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/schemas.py): `SceneQuery`, `SceneMetadata`, `ManifestAsset`, `SceneManifest`, `Sen1Floods11Chip`, `ProcessedScene`, `ChangeResult`, `ValidationReport`.
  - [errors.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/errors.py): `ChecksumMismatchError`, `CorruptTileError`, `ExcessiveNodataError`, `InvalidCRSError`, `MissingPolarizationError`, `IncompatiblePairError`, `CatalogOfflineError` — each carrying actionable `.remediation` guidance.
- **Catalog Clients** ([catalog.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/ingest/catalog.py)):
  - `CDSEStacClient` (Copernicus Data Space Ecosystem STAC `/v1/search`) and `ASFCatalogClient` (`asf_search`), unified under `search_scenes(query, provider=...)`, with offline JSON fixture replay.
- **Resumable Downloader** ([downloader.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/ingest/downloader.py)):
  - `estimate_download_size()` dry run, HTTP `Range` resume (`206 Partial Content`), exponential backoff on `429`/`5xx`, SHA-256 & MD5 checksum verification.
- **Sen1Floods11 Loader & Synthetic Fallback** ([sen1floods11.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/ingest/sen1floods11.py)):
  - Verified live v1.1 GeoTIFF layout (`S1Hand`: float32 `(2, 512, 512)`, `EPSG:4326`, bands `('VV', 'VH')` in dB, `nodata=NaN`; `LabelHand`: int16 `{-1, 0, 1}`). Includes deterministic `generate_synthetic_chip()` fallback.
- **Metadata Extractor & Integrity Validators** ([metadata.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/ingest/metadata.py), [validators.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/ingest/validators.py)):
  - Extracts acquisition time, orbit pass, relative orbit, polarizations, mode, incidence angle, spacing, CRS, product version, and baseline.
  - Validates checksums, corrupt/empty tiles, nodata ratio, CRS/transform sanity, polarization completeness (`VH`), and bi-temporal pair compatibility (same relative orbit & pass direction, temporal gap bounds, Shapely spatial overlap).
- **Reproducible Manifests & CLI** ([manifest.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/ingest/manifest.py), [cli.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/cli.py)):
  - `echo-sar ingest search|download|validate|manifest` and one-command demo ingestion script [scripts/ingest_demo.sh](file:///home/yusuf/Desktop/Echo_SAR/scripts/ingest_demo.sh).

## 2. How to Run

On a clean machine:

```bash
bash scripts/ingest_demo.sh
```

This ingests and SHA-256-verifies all 5 demo event manifests (`manifests/India_demo.json`, `manifests/Pakistan_demo.json`, `manifests/Bolivia_demo.json`, `manifests/Ghana_demo.json`, `manifests/Spain_demo.json`).

## 3. Results & Verification

- **Demo Events Ingested & Verified**: 5 events (10 GeoTIFF assets total: `S1Hand` + `LabelHand` per event), all passing `validate_raster_tile` (`EPSG:4326`, `VV`+`VH` present) and `echo-sar ingest validate`.
- **Tests**: `14 passed` across unit tests, injected-fault tests, Hypothesis property tests (`test_pair_compatibility_property_valid_pairs`), and offline replay tests.
- **Coverage**: `86.21%` on `echo_sar_core` (`>=85%` threshold met).
- **Lint & Typecheck**: `ruff check .`, `ruff format --check .`, and `mypy packages/echo_sar_core/src` (strict) all passed.

## 4. Known Limitations & Open Risks

- `dvc` CLI is not installed in the host environment; manifests are tracked as git-committed JSON under `manifests/*.json` with SHA-256 hashes pointing to `data/raw/` (DVC `.dvc` wrappers can be added seamlessly once `dvc` is installed).
- CDSE OData product zip downloads require OIDC credentials in `.env`; M1 demo ingestion uses public Sen1Floods11 COGs + verified CDSE STAC metadata.
