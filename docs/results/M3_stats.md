# M3 Signal & Statistical Analysis Report — India_demo

**Chip**: `India_1050276` | **Valid Pixels**: `255185` | **Water Fraction**: `19.20%`

## 1. Class Backscatter Distributions (VH dB)

| Class | N | Mean (dB) | Std (dB) | Gamma (k, theta) | LogNormal (mu, sigma) | K-dist (alpha, mu) |
|---|---|---|---|---|---|---|
| **Water (1)** | 49005 | -21.3436 | 4.2056 | (1.3565, 0.008167) | (-4.9146, 0.9684) | (1.7991, 0.011079) |
| **Not Water (0)** | 206180 | -15.8906 | 3.1604 | (2.21, 0.014862) | (-3.6589, 0.7277) | (1.8006, 0.032845) |

- **Hartigan Dip Bimodality Test (VH)**: `dip = 0.00001`, `p = 1.0000`

![Class Distributions](figures/m3_class_distributions_0640ad82.png)

## 2. Polarization Separability (Water vs. Not Water)

Best separating channel: **`VH`**

| Channel | Bhattacharyya | Jeffries-Matusita (0-2) | Cohen's d (95% Bootstrap CI) |
|---|---|---|---|
| `VV` | 0.1573 | 0.2911 | -1.1222 [-1.0701, -0.8939] |
| `VH` | 0.2887 | 0.5016 | -1.6103 [-1.5546, -1.3678] |
| `VH_minus_VV` | 0.0457 | 0.0893 | -0.5642 [-0.6215, -0.4354] |
| `VV_minus_VH` | 0.0457 | 0.0893 | 0.5642 [0.4354, 0.6215] |

![Polarization Separability](figures/m3_polarization_separability_0640ad82.png)

## 3. Spatial Statistics (VH dB)

- **Global Moran's I (4-neighbor rook)**: `0.88438`
- **GLCM Texture**: Contrast=`0.4326`, Homogeneity=`0.8148`, Energy=`0.1351`, Entropy=`3.5316`

![Empirical Variogram](figures/m3_variogram_0640ad82.png)

## 4. Speckle Experiment E2 (Filter x Window Trade-off)

| Filter | Window | ENL Gain | Edge Pres. (EPI) | JM After (Delta) | Boundary Blur (%) |
|---|---|---|---|---|---|
| boxcar | 3x3 | 1.398x | 0.9319 | 0.5811 (+0.0795) | 30.86% |
| boxcar | 5x5 | 1.873x | 0.6313 | 0.5942 (+0.0926) | 53.64% |
| boxcar | 7x7 | 2.317x | 0.3033 | 0.5669 (+0.0653) | 67.23% |
| lee | 3x3 | 1.316x | 0.9644 | 0.5865 (+0.0849) | 26.73% |
| lee | 5x5 | 1.53x | 0.9254 | 0.6237 (+0.1221) | 41.52% |
| lee | 7x7 | 1.663x | 0.9203 | 0.6287 (+0.1271) | 48.4% |
| refined_lee | 3x3 | 1.397x | 0.9196 | 0.6101 (+0.1085) | 37.9% |
| refined_lee | 5x5 | 1.397x | 0.9196 | 0.6101 (+0.1085) | 37.9% |
| refined_lee | 7x7 | 1.555x | 0.9116 | 0.6156 (+0.1140) | 45.3% |
| gamma_map | 3x3 | 1.267x | 0.9656 | 0.5824 (+0.0808) | 23.32% |
| gamma_map | 5x5 | 1.356x | 0.9262 | 0.612 (+0.1104) | 31.45% |
| gamma_map | 7x7 | 1.342x | 0.9165 | 0.6142 (+0.1126) | 32.33% |

![E2 Speckle Tradeoff](figures/m3_e2_speckle_tradeoff_0640ad82.png)

### Counter-Intuitive Finding
While naive expectation assumes edge-preserving `refined_lee` (5x5) strictly dominates `boxcar` (5x5) on all downstream metrics, on `India_demo` `boxcar` 5x5 achieved JM=0.5942 (ENL gain=1.873x) vs. `refined_lee` 5x5 JM=0.6101 (ENL gain=1.397x), at the cost of 53.64% boundary gradient blur vs. 37.9% for `refined_lee`. Thus JM separability alone rewards isotropic over-smoothing unless paired with Boundary F-score / gradient preservation.

## 5. Temporal Baseline Foundation (`xarray`)

- **6-date stack**: Mean flood-pixel anomaly z-score = `-5.235`; harmonic residual std = `1.386 dB`.
