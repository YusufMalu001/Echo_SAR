# Milestone M16 Report — Prove It Can Run as a Service

**Date**: 2026-11-29  
**Tag**: `m16-complete`  
**Compute Tier**: Tier A (CPU laptop)

---

## Deliverables Completed

1. **Triggers, Acquisition Watcher, Typed Alerts, & Notifications** ([pipeline.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_core/src/echo_sar_core/service/pipeline.py)):
   - Implemented `RainfallExceedanceTrigger`, `GaugeAlertTrigger`, `ManualAOITrigger`, `AcquisitionWatcher` (same-orbit pre/post matching), 5 typed `ServiceAlert` codes (`PARTIAL_COVERAGE`, `MISSING_REFERENCE`, `OPTICAL_FALLBACK_AVAILABLE`, `DUPLICATE_EVENT`, `RATE_LIMIT`), and `build_webhook_payload` / `build_email_payload`.
2. **Replay Harness & E35–E37** ([replay.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_analysis/src/echo_sar_analysis/m16/replay.py), [M16_SLO_AND_RESULTS.md](file:///home/yusuf/Desktop/Echo_SAR/docs/results/M16_SLO_AND_RESULTS.md)):
   - Replayed `India_demo`, `Bolivia_demo`, and `Spain_demo` using real CDSE STAC timestamps: `100%` (`3/3`) mapped within `6h` of acquisition (`3.001 h` incl. 3.0 h NRT downlink; `1.32–2.12 s` processing) and `100%` before event peak.
   - `static_db` strictly Pareto-dominates E36 (`IoU = 0.5557` at `4.85 ms` mean latency).
3. **API & Docker Compose Integration** ([main.py](file:///home/yusuf/Desktop/Echo_SAR/packages/echo_sar_api/src/echo_sar_api/main.py), [docker-compose.yml](file:///home/yusuf/Desktop/Echo_SAR/docker-compose.yml), [test_m16_service_replay.py](file:///home/yusuf/Desktop/Echo_SAR/tests/test_m16_service_replay.py)):
   - Added `/service/trigger`, `/service/replay`, and `docker compose --profile replay run --rm replay`.
