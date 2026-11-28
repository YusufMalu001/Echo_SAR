# M9 Extension Results (`SYNTHETIC` Maritime & Cross-Application)

> All M9 quantitative metrics below are marked **SYNTHETIC** (generated from K-distributed clutter + vessel/burn-scar simulation) to respect scale discipline without bulk SSDD/HRSID downloads.

## 1. Maritime Ship Detection (5 Test Scenes, 95% Bootstrap CI)
| Method | Precision | Recall | F1 [95% CI] |
|---|---|---|---|
| `ca_cfar` | 0.1909 | 0.993 | 0.3203 [0.3161, 0.3258] |
| `two_param_cfar_kdist` | 0.519 | 0.4539 | 0.4838 [0.4658, 0.5017] |
| `tiny_ship_net` | 1.0 | 0.1217 | 0.2091 [0.1117, 0.3266] |

## 2. Sea-State Sensitivity (`two_param_cfar`, K-dist)
| Sea-State Roughness | Precision | Recall | F1 |
|---|---|---|---|
| 0.5 | 0.5806 | 0.4696 | 0.5192 |
| 1.0 | 0.5155 | 0.4348 | 0.4717 |
| 2.0 | 0.4138 | 0.4174 | 0.4156 |
| 3.5 | 0.2885 | 0.3913 | 0.3321 |

## 3. Edge Path: ONNX FP32 vs. INT8 (`onnxruntime` CPU)
| Variant | Size (KB) | Latency (ms) | Peak Mem (MB) | F1 |
|---|---|---|---|---|
| `onnx_fp32` | 1.61 | 5.36 | 0.0 | 0.0508 |
| `onnx_int8` | 6.29 | 39.05 | 0.0 | 0.0508 |

## 4. Cross-Application Change Detection (Burn-Scar Canopy Loss)
- **IoU by Method**: `{'log_ratio_otsu': 0.8745, 'gamma_glrt_cfar': 0.0, 'gmm_mrf': 0.9358}`
- **Transferred**: log_ratio_otsu, gamma_glrt_cfar, gmm_mrf, postprocess_flood_mask (MMU + morphology)
- **Adaptation Needed**: Burn scars/landslides can show backscatter increase under wet soil or decrease under canopy loss; bidirectional |log-ratio| is needed in general.
