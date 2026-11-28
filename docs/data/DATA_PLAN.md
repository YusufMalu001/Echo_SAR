# ECHO-SAR Data Plan

All endpoints, collection names, schemas, and scene IDs below were verified live on `2026-11-28` and logged in [docs/SOURCES.md](file:///home/yusuf/Desktop/Echo_SAR/docs/SOURCES.md).

---

## 1. Core Datasets & Access Paths

### 1.1 Sen1Floods11 (Primary Benchmark)
- **Access**: Google Cloud Storage `gs://sen1floods11/v1.1/` (repo: `https://github.com/cloudtostreet/Sen1Floods11`).
- **Splits**: Geographic event-based CSVs under `v1.1/splits/flood_handlabeled/`:
  - `flood_train_data.csv`, `flood_valid_data.csv`, `flood_test_data.csv`
- **Format & Labels**: `512x512` COGs in `EPSG:4326` at 10 m spacing (`EVENT_CHIPID_LAYER.tif`):
  - `QC` (Int16): `-1` No Data / Not Valid, `0` Not Water, `1` Water
  - `S1` (Float32, 2 bands): `0: VV`, `1: VH` (dB)
  - `S2` (UInt16, 13 bands): Sentinel-2 MSI L1C TOA reflectance (scaled by 10000)
- **Scale discipline**: Full bucket is ~14 GB; for M1–M3 laptop CPU runs we will manifest and cache a **demo subset** (~20–40 hand-labeled chips across our 5 demo events, `<500 MB`) before any full-split download.

### 1.2 Sentinel-1 GRD (Copernicus Data Space Ecosystem STAC)
- **Endpoint**: `https://stac.dataspace.copernicus.eu/v1`
- **Collection**: `sentinel-1-grd` (IW mode, GRDH, VV+VH)
- **Role**: Pre-flood baseline scenes for bi-temporal/multi-temporal change detection (E2, E6, E7) and raw GRD input for preprocessing comparison (E3).

### 1.3 Sentinel-1 RTC (ASF Search & HyP3 API)
- **Search API**: `https://api.daac.asf.alaska.edu/services/search/param`
- **On-demand RTC API**: `https://hyp3-api.asf.alaska.edu` (GAMMA-based $\gamma^0$ RTC, CC0 1.0 license for outputs)
- **Role**: Gold-standard terrain-flattened $\gamma^0$ RTC reference for E3/E4.

### 1.4 Sentinel-2 L2A (Optical Comparison)
- **Endpoint**: `https://stac.dataspace.copernicus.eu/v1`
- **Collection**: `sentinel-2-l2a`
- **Role**: Cloud-free optical NDWI/MNDWI visual cross-check and failure-case diagnostics (E10).

### 1.5 Auxiliary Terrain & Water Masks
- **Copernicus DEM GLO-30**: `s3://copernicus-dem-30m` (AWS Open Data, `eu-central-1`, 30 m COG, `--no-sign-request`). Used for slope masking and computing **HAND** (Height Above Nearest Drainage).
- **JRC Global Surface Water**: Occurrence & seasonality layers (30 m, Pekel et al. 2016; Copernicus Open Access Policy). Used in E8 to separate permanent water from new floodwater.

---

## 2. Selected Demo Flood Events (5 Climates, Including India)

All Sentinel-1 GRD and Sentinel-2 L2A scene IDs below were verified via live `POST https://stac.dataspace.copernicus.eu/v1/search` queries on `2026-11-28`:

| Event | Climate / Regime | Post-Flood S1 GRD Scene ID (Verified) | Pre-Flood S1 GRD Scene ID (Verified) | Post-Flood S2 L2A Scene ID (Verified) | Sen1Floods11 Overlap |
|---|---|---|---|---|---|
| **India (Assam, Jul 2020)** | Tropical Monsoon / Braided River | `S1A_IW_GRDH_1SDV_20200727T235526_20200727T235551_033647_03E64C_40A3_COG` | `S1A_IW_GRDH_1SDV_20200516T235521_20200516T235546_032597_03C685_E999_COG` | `S2A_MSIL2A_20200804T042711_N0500_R133_T46RDQ_20230421T094048` | India event ID 3 (`2016/08/12`) in Sen1Floods11 |
| **Pakistan (Sindh, Aug–Sep 2022)** | Arid / Semi-Arid Mega-Flood | `S1A_IW_GRDH_1SDV_20220908T133635_20220908T133700_044914_055D60_5AEE_COG` | `S1A_IW_GRDH_1SDV_20220530T132819_20220530T132844_043441_052FEA_A30D_COG` | `S2B_MSIL2A_20220915T055639_N0510_R091_T42RVR_20240729T134315` | Pakistan event ID 6 (`2017/06/28`) in Sen1Floods11 |
| **Bolivia (Beni, Feb 2018)** | Tropical Savanna / Wetland | `S1B_IW_GRDH_1SDV_20180228T225109_20180228T225134_009829_011C65_0155_COG` | `S1B_IW_GRDH_1SDV_20171130T095020_20171130T095045_008509_00F17A_C9B7_COG` | `S2A_MSIL2A_20180305T143751_N0500_R096_T20LKK_20231026T020804` | Event ID 1 (`2018/02/15`, 224 train / 15 val) |
| **Ghana (Northern, Sep–Oct 2018)** | Semi-Arid / Savannah | `S1A_IW_GRDH_1SDV_20181001T181108_20181001T181133_023946_029D64_F8B2_COG` | `S1A_IW_GRDH_1SDV_20180627T181104_20180627T181129_022546_027136_9667_COG` | `S2B_MSIL2A_20181004T102019_N0500_R065_T30PYS_20230620T103803` | Event ID 2 (`2018/09/18`, 181 train / 53 val) |
| **Spain (Segura, Sep 2019)** | Mediterranean / Urban-Ag Flash | `S1A_IW_GRDH_1SDV_20190923T175416_20190923T175441_029152_034F52_0DE9_COG` | `S1B_IW_GRDH_1SDV_20190731T175320_20190731T175345_017381_020AF0_5C64_COG` | `S2B_MSIL2A_20190928T105029_N0500_R051_T30SYH_20230703T175739` | Event ID 9 (`2019/09/17`, 146 train / 30 val) |

---

## 3. Caching, Manifests, & Stop-Condition Fallback

- Every downloaded asset is hashed (`sha256`), recorded in `SceneManifest`, and tracked with DVC under `data/`.
- **Stop condition**: If any external dataset/API is unreachable after 3 verified attempts, `echo_sar_core` will generate a deterministic **synthetic SAR flood scene** (Gamma-distributed speckle over simulated river/floodplain geometry + DEM), tag `ValidationReport.synthetic_fallback_used = true` and `SYNTHETIC` in all reports, and continue without blocking CI.
