# Data Card — ECHO-SAR Demo & Benchmark Datasets

- **Primary Benchmark**: Sen1Floods11 v1.1 (`gs://sen1floods11/v1.1/`, Bonafilia et al., CVPRW 2020).
- **Demo Subset (5 Climates)**: `India_1050276`, `Pakistan_43105`, `Bolivia_129334`, `Ghana_895194`, `Spain_1199913` — all SHA-256 verified in `manifests/*.json`.
- **Inspected Schema**:
  - `S1Hand`: `float32 (2, 512, 512)`, `EPSG:4326`, bands `('VV', 'VH')` in dB, `nodata=NaN`.
  - `LabelHand`: `int16 (1, 512, 512)`, `{-1: no_data, 0: not_water, 1: water}`.
- **Known Biases & Caveats**:
  - Hand labels are derived with Sentinel-2 optical assistance, so floodwater under dense canopy is underrepresented.
  - Sparse-flood chips (e.g., `Pakistan_43105` with 271 water pixels) exhibit extreme relative area-error percentages.
