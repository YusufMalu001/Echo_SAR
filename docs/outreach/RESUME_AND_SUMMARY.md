# Resume Bullets & One-Page Project Summary

## Resume Bullets
- Architected **ECHO-SAR** (`v1.0.0`), an end-to-end Sentinel-1 SAR flood-mapping platform (Typer CLI, FastAPI + SQLite SSE worker, Next.js + MapLibre workbench, Docker Compose) with `55` automated tests and byte-identical `make reproduce` verification.
- Implemented 8 linear-domain SAR speckle filters (`Refined Lee`, `Gamma-MAP`, `NLM`, `Quegan-Yu`) and 11 flood/change detectors (`HSBA`, `Gamma GLRT CFAR`, `GMM-MRF`, `Student-t`), achieving `0.8425` LOEO IoU on held-out `Bolivia_demo` (`55.62 ms` @ `512x512`).
- Quantified optical-vs-SAR cloud crossover (`40.0%` cloud cover) and split-conformal OOD coverage degradation (`90.0% -> 61.24%`) across 5 global climate regimes.

## One-Page Summary
ECHO-SAR bridges reproducible Earth-observation science and production geospatial engineering: every experiment (E1–E13) is YAML-configured, validated with scene-level bootstrap 95% CIs and zero-leakage LOEO, and served interactively via FastAPI and Next.js.
