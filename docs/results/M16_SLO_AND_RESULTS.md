# Milestone M16 SLOs & Service Replay Results (`docs/results/M16_SLO_AND_RESULTS.md`)

**Config Hash**: `5dcb2bf1cf` | **Compute Tier**: Tier A (CPU)  
**Replay Command**: `docker compose --profile replay run --rm replay` (or `POST /service/replay`)

---

## Service Level Objectives (SLOs)

| Stage / Metric | Target SLO | Observed (3-Event Replay) | Status |
|---|---|---|---|
| Trigger + STAC Watch | `< 100 ms` | `0.02 – 0.04 ms` | **PASS** |
| Data Load + Fast-Path Detect (`static_db`) | `< 500 ms` / chip | `18.6 – 37.5 ms` | **PASS** |
| Hydrology Postprocess (D8 HAND + Connectivity) | `< 5.0 s` / chip | `1.30 – 2.10 s` | **PASS** |
| End-to-End Chip Processing | `< 10.0 s` / chip | `1.32 – 2.12 s` | **PASS** |
| Acquisition-to-Published-Map (incl. 3.0 h S1 NRT downlink) | `<= 6.0 h` | `3.001 h` (`3/3 = 100%`) | **PASS** |

---

## E35 & E37: Historic 3-Event Replay (Real CDSE STAC Timestamps)

| Event | S1 Acquisition (UTC) | Processing (s) | Trigger-to-Map (h) | Acq-to-Map (h) | Before Peak? | 6h / 12h / 24h |
|---|---|---|---|---|---|---|
| `India_demo` | `2016-08-12T23:46:51Z` | 1.9556 | 20.781 | 3.001 | Yes | Yes / Yes / Yes |
| `Bolivia_demo` | `2018-02-15T09:50:20Z` | 1.3245 | 12.839 | 3.000 | Yes | Yes / Yes / Yes |
| `Spain_demo` | `2019-09-17T06:01:41Z` | 2.1195 | 9.029 | 3.001 | Yes | Yes / Yes / Yes |

---

## E36: Accuracy–Latency Trade-Off ($N=30$ Sen1Floods11 Chips)

| Detector | Pooled IoU | Mean Latency (ms) | P95 Latency (ms) |
|---|---|---|---|
| **`static_db`** | **0.5557** | **4.85** | **6.02** |
| `otsu` | 0.2316 | 8.40 | 10.52 |
| `kittler_illingworth` | 0.3760 | 15.12 | 17.96 |
| `hsba` | 0.3760 | 22.48 | 33.15 |
| `gmm_mrf` | 0.2452 | 487.04 | 746.33 |

- **Figure**: `docs/figures/m16_accuracy_latency_pareto_5dcb2bf1cf.png`
