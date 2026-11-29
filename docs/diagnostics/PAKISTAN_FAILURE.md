# Diagnostic Report: `Pakistan_demo` (`Pakistan_43105`) Failure Analysis

**Date**: 2026-11-29  
**Milestone**: M10 (Part A)  
**Target Chip**: `data/raw/Pakistan_demo/Pakistan_43105_S1Hand.tif` & `Pakistan_43105_LabelHand.tif`

---

## Step-by-Step Evidence

### 1. Reference-Positive Pixel Counts (5 Demo Events)
| Event | Chip ID | Valid Pixels (`label >= 0`) | Positive Pixels (`label == 1`) | Positive Fraction (%) | `< 0.5%` Flag |
|---|---|---|---|---|---|
| `India_demo` | `India_1050276` | 255,185 | 49,005 | 19.2037% | No |
| `Pakistan_demo` | `Pakistan_43105` | 261,675 | **271** | **0.1036%** | **YES (`< 0.5%`)** |
| `Bolivia_demo` | `Bolivia_129334` | 237,814 | 156,643 | 65.8679% | No |
| `Ghana_demo` | `Ghana_895194` | 252,706 | 8,697 | 3.4415% | No |
| `Spain_demo` | `Spain_1199913` | 262,143 | 10,090 | 3.8490% | No |

`Pakistan_43105` has only **271** reference-positive pixels (**0.1036%** of valid pixels, ~0.0271 km² at 10 m resolution).

### 2. JRC Permanent-Water Overlay on False Positives (`otsu + refined_lee`)
Fetched `JRCWaterHand` (`https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/JRCWaterHand/<chip>_JRCWaterHand.tif`) for all 5 demo chips:

| Event | JRC Perm. Water (px) | Total FP (px) | FP inside JRC Perm. Water (px) | FP Fraction in JRC (%) |
|---|---|---|---|---|
| `India_demo` | 4,869 | 26,257 | 240 | 0.91% |
| `Pakistan_demo` | **0** | **54,001** | **0** | **0.00%** |
| `Bolivia_demo` | 4,152 | 10,328 | 91 | 0.88% |
| `Ghana_demo` | 0 | 354 | 0 | 0.00% |
| `Spain_demo` | 3,672 | 42,475 | 138 | 0.32% |

Permanent water is **not** the cause of `Pakistan_demo` false positives (`0.00%` overlap).

### 3. Spatial Registration Check (`±20 px` Shift Sweep)
Exhaustive `(dy, dx) ∈ [-20, +20] × [-20, +20]` shift sweep between `otsu + refined_lee` predictions and `LabelHand == 1`:

| Event | Unshifted IoU | Best Shift `(dy, dx)` | Best Shifted IoU | IoU Gain |
|---|---|---|---|---|
| `India_demo` | 0.4591 | `(0, 1)` | 0.4675 | `+0.0084` |
| `Pakistan_demo` | **0.0005** | `(-17, 4)` | **0.0015** | **`+0.0010`** |
| `Bolivia_demo` | 0.8752 | `(1, 1)` | 0.8815 | `+0.0063` |
| `Ghana_demo` | 0.7464 | `(-3, 0)` | 0.7670 | `+0.0206` |
| `Spain_demo` | 0.1551 | `(1, 1)` | 0.1578 | `+0.0027` |

Misregistration is **not** the cause (`IoU` remains `0.0015` at the best shift).

### 4. Raw File Label Codes, Polarity, & Ignore Label (`-1`) Verification
- `Pakistan_43105_S1Hand.tif`: `float32`, shape `(2, 512, 512)`, `CRS=EPSG:4326`, bands `('VV', 'VH')` in dB (`VV ∈ [-28.29, 2.75]`, `VH ∈ [-47.59, -8.07]`, `733` NaN pixels).
- `Pakistan_43105_LabelHand.tif`: `int16`, shape `(1, 512, 512)`, `nodata=None`, unique values `{-1: 469, 0: 261404, 1: 271}`.
- `compute_scene_metrics` (`packages/echo_sar_analysis/src/echo_sar_analysis/validation/metrics.py`) sets `valid = label_raw != -1` and `truth = label_raw == 1`, excluding `-1` from all confusion counts. Polarity and label encoding are handled correctly.

### 5. SAR Acquisition vs. Label Time Gap (`Sen1Floods11_Metadata.geojson`)
- Pakistan (`ID=6`, `ISO_CC=PAK`): `s1_date = 2017/06/28`, `s2_date = 2017/06/28` (**0-day gap**).
- Other demo events: `Bolivia` (0d), `India` (0d), `Ghana` (1d), `Spain` (1d).
- All within Sen1Floods11's coincident-acquisition hand-labeling specification. Time gap is **not** the cause.

### 6. Cached Copernicus DEM GLO-30, Slope, & HAND Re-evaluation
Cached 30 m Copernicus DEM GLO-30 (`Copernicus_DSM_COG_10_*_DEM.tif` via AWS S3 `/vsicurl/`) resampled bilinearly to each chip's `(512, 512)` grid (`data/raw/<event>/<chip>_CopernicusDEM.tif`), and recomputed slope (`<= 15°`), D8 HAND (`<= 15 m`), and JRC permanent-water exclusion:

| Event | DEM Elevation Range (m) | Slope > 15° Excl (%) | HAND <= 15m Keep (%) | Base `otsu+refined_lee` IoU | Terrain+JRC Masked IoU |
|---|---|---|---|---|---|
| `India_demo` | 52.0 – 85.1 | 0.72% | 99.8% | 0.4591 | 0.4045 |
| `Pakistan_demo` | 198.6 – 208.8 | 0.00% | 100.0% | **0.0005** | **0.0005** |
| `Bolivia_demo` | 143.5 – 157.1 | 0.01% | 100.0% | 0.8752 | 0.8523 |
| `Ghana_demo` | 83.9 – 114.5 | 0.00% | 100.0% | 0.7464 | 0.7464 |
| `Spain_demo` | -1.0 – 78.1 | 0.29% | 97.2% | 0.1551 | 0.0909 |

---

## Root Cause Conclusion & Fix

1. **Primary Root Cause — Near-Empty Reference + Unimodal Thresholding Collapse**:
   `Pakistan_43105` is a near-empty chip (`0.1036%` flood pixels, 271 px). Bimodal/unsupervised thresholding (`otsu`, `kittler_illingworth`, `hsba`, `gmm_mrf`) forces a two-class split on unimodal dry-land backscatter, producing **54,001 false-positive pixels** (`5.4001 km²` false-alarm area) and collapsing chip-level IoU to `0.0005` while inflating relative `Area Err` to `+19,826%`.
2. **Secondary Cause — Metric Policy Flaw**:
   Averaging chip-level IoU and relative `Area Err (%)` across near-empty chips (`< 0.5%` positive) produces degenerate scores. Under the **v2 Metric Policy (Part B)**, pooled event-level IoU/F1 is primary, chip-level IoU is restricted to chips with `>= 0.5%` reference-positive area, and near-empty chips report **false-alarm area ($\text{km}^2$)** instead of IoU.
3. **Terrain Layer Guard Fix**:
   Added `MissingTerrainLayerError` (`echo_sar_core.errors`) and strict terrain-layer verification in evaluation pipelines so terrain-masked evaluations **fail loudly** if DEM/HAND/JRC layers are missing rather than silently falling back to proxy or synthetic layers.
