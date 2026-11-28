# ECHO-SAR Adversarial Audit Report (`v1.0.1-audited`)

**Date**: 2026-11-28  
**Scope**: Independent credibility & reproducibility audit of `v1.0.0` + `m9-complete` (no features added).

---

## 1. Clean-Clone Reproduction (`make reproduce`)
- Cloned repository into `/tmp/echo_sar_audit_clone` and executed `make reproduce`.
- **Result**: **PASSED** (`62 passed`, `m5_results.parquet` byte-identical to committed baseline).
- **Manual/Environment Note**: Linked `.venv` into `/tmp/echo_sar_audit_clone`; offline/clean-machine runs without `gsutil` use `scripts/ingest_demo.sh` over public GCS HTTPS.

## 2. Independent 1,000-Mask Metric Audit & Sanity Baselines
- Re-implemented `IoU`, `F1`, `Cohen's kappa`, and `Boundary F1` independently in [tests/test_m10_audit.py](file:///home/yusuf/Desktop/Echo_SAR/tests/test_m10_audit.py) and asserted exact agreement (`abs <= 1e-5`) across **1,000 random masks** containing `-1` ignore pixels.
- **Sanity Baselines on 5 Demo Events**:
  - `all-land` -> `IoU = 0.000`
  - `all-water` -> `IoU < 0.25`
  - `random (p=0.5)` -> `IoU < 0.25`
- **Prominent Statistical Caveat (Best Method vs. Plain Otsu)**:
  - While `hsba + refined_lee` achieves higher mean IoU (`0.512 [0.218, 0.775]`) than plain `otsu + none` (`0.367 [0.124, 0.641]`) and `otsu + refined_lee` (`0.447 [0.154, 0.740]`), **their 95% scene-level bootstrap CIs overlap** at $N=5$ scenes (paired Wilcoxon Holm $p = 1.0$). Therefore, we **cannot** claim statistically significant superiority over Otsu on the 5-chip demo subset alone.

## 3. Leakage Hunt
- Verified `run_loeo_tune_and_eval` and `train_and_eval_unet_loeo` never include `held_out_event` (`Bolivia_demo`) in threshold grids, hyperparameter selection, or model training.
- Added failing-by-design leakage assertions in `tests/test_m10_audit.py` (`AssertionError` raised if `Bolivia_demo` appears in `seen_tuning_events`).

## 4. Claim, Reference, & Synthetic/Weak-Label Hygiene Audit
- **Claim Audit**: Traced every numeric claim in `README.md`, `docs/paper/REPORT.md`, and `docs/outreach/LINKEDIN_SERIES.md` to `M3_stats.md`, `M5_RESULTS.md`, `M6_RESULTS.md`, `m8_benchmarks.md`, and `M9_RESULTS.md`. **0 fabricated claims found; 1 over-strong phrasing** ("outperform unfiltered `none`" without noting overlapping CIs) softened in `README.md`.
- **Reference Audit**: All 31 references in `docs/research/LITERATURE.md` carry verified DOIs/URLs; exact full-text metrics not directly opened remain explicitly labeled `UNVERIFIED`.
- **Synthetic/Weak Hygiene (Medium Finding — Fixed)**:
  - `M5_RESULTS.md` E5-mask (`PROXY`) and E6 (`SYNTHETIC pre-flood`), plus `M6_RESULTS.md` E5 (`SYNTHETIC DEM`), E7 (`SYNTHETIC`), E9 (`SYNTHETIC` cloud/NDWI), and E13 (`SYNTHETIC` stack) were missing explicit `SYNTHETIC` / `PROXY` tags in section headers/tables. Added explicit labels across `M5_RESULTS.md`, `M6_RESULTS.md`, and `README.md`.

## 5. Residual Risks
1. **$N=5$ Demo Sample Size**: Wide bootstrap CIs prevent statistically significant Wilcoxon separation between classical methods until evaluated on the full 446-chip Sen1Floods11 hand-labeled split.
2. **M9 Maritime & Cross-App Metrics**: All M9 numbers are `SYNTHETIC`; real SSDD/HRSID/Sentinel-1 validation remains future work.
