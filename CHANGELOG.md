# Changelog

## [1.0.0] - 2026-11-28
### Added
- **M0–M1**: Research literature map (31 verified refs), architecture, CDSE STAC + ASF + Sen1Floods11 ingestion, integrity validators, and SHA-256 manifests.
- **M2**: Interchangeable `HyP3RTCPreprocessor`, `SNAPGPTPreprocessor`, and `FromScratchNumpyPreprocessor`, 8 linear-domain speckle filters, DEM slope/shadow/HAND/JRC masks, and QC/E3b parity.
- **M3**: `echo_sar_analysis.stats` (Gamma/LogNormal/K fits, Hartigan dip, JM/Bhattacharyya, GLCM, Moran's I, `xarray` temporal baselines) and `M3_stats.md`.
- **M4**: `ChangeDetector` interface with 11 flood/change detection algorithms, morphological/MMU/mask postprocessing, and `echo-sar detect run|sweep`.
- **M5**: `echo_sar_analysis.validation` (metrics verified vs `scikit-learn`, scene-level bootstrap CIs, Wilcoxon + Holm, error atlases, zero-leakage LOEO) and `M5_RESULTS.md`.
- **M6**: Terrain/robustness/generalization/optical-crossover/U-Net/conformal-uncertainty experiments (`E3b, E5, E7, E8, E9, E11, E12, E13`) and `M6_RESULTS.md`.
- **M7**: `echo_sar_api` (FastAPI, SQLite jobs, SSE, GeoJSON/GeoTIFF/PDF exports), `echo_sar_web` (Next.js + MapLibre + Tailwind), and `docker-compose.yml`.
- **M8**: `make reproduce`, red-team regression suite, runtime/memory benchmarks, MkDocs Material docs, `REPORT.pdf`, `CITATION.cff`, and outreach kit.
