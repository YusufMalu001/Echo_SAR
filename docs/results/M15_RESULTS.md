# Milestone M15 Results — Hydrology, FwDET Depth, Exposure, & India Case Study (`docs/results/M15_RESULTS.md`)

**Config Hash**: `9e11fc3e07` | **Compute Tier**: Tier A (CPU)

---

## E32: Hydrologic Connectivity Filter (11 Sen1Floods11 Events, 44 Stratified Chips)

- **Mean False-Positive Reduction**: **`35.57%`** (exceeds `10%` target).
- **Mean Recall Loss**: **`0.88%`** (within `<= 2.0%` target on all 11 events).
- Event IoU improves on **11/11** events (e.g., `Ghana`: `0.1136 -> 0.3969`, `India`: `0.7066 -> 0.7628`, `Paraguay`: `0.5135 -> 0.5899`, `USA`: `0.2654 -> 0.3474`).

---

## E33: FwDET Floodwater Depth Sensitivity (`India_Assam`, `UNVALIDATED`)

| DEM Perturbation | Mean Depth (m) | P95 Depth (m) | Status |
|---|---|---|---|
| `dem_noise_0.0m` (30m GLO-30) | 0.1827 | 1.2256 | `UNVALIDATED` |
| `dem_90m_res` | 0.2009 | 1.3759 | `UNVALIDATED` |
| `dem_noise_1.0m` | 0.4355 | 2.3960 | `UNVALIDATED` |
| `dem_noise_2.0m` | 0.7542 | 4.2445 | `UNVALIDATED` |
| `dem_noise_5.0m` | 1.6659 | 9.8156 | `UNVALIDATED` |

---

## E34: India Case Study Impact & Ensemble Uncertainty

| Event (Basin) | Reference Strength | Flooded Area ($\text{km}^2$) [Min, Max] | Exposed Pop [Min, Max] | Cropland ($\text{km}^2$) [Min, Max] | Built-up ($\text{km}^2$) [Min, Max] |
|---|---|---|---|---|---|
| **India Assam** (Brahmaputra, `2016-08-12`) | `STRONG` (`LabelHand`) | `3.624 [0.300, 6.737]` | `2,089 [187, 3,853]` | `2.510 [0.073, 4.876]` | `0.005 [0.000, 0.015]` |
| **India Bihar** (Ganges/Kosi, `2017-08-23`) | `WEAK` (CDSE S1 verified; no public agency vector) | `22.305 [19.538, 24.891]` | `42,141 [36,788, 47,128]` | `12.698 [12.601, 12.756]` | `1.786 [1.441, 1.999]` |

- **Automated Artifacts**: `India_Assam_impact.pdf`, `India_Assam_impact.gpkg`, `India_Bihar_impact.pdf`, `India_Bihar_impact.gpkg` under `docs/results/impact_reports/`.
- **Figure**: `docs/figures/m15_connectivity_and_depth_sens_9e11fc3e07.png`.
