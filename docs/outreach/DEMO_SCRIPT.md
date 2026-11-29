# ECHO-SAR v2.0.0 — 3-Minute Demo Script

1. **[0:00–0:45] Reproducibility & ECHO-Bench**: Run `make reproduce-v2` to regenerate `benchmarks/echo_bench/LEADERBOARD.md`, `docs/paper/REPORT.pdf`, and verify all 87+ tests pass.
2. **[0:45–1:30] Interactive Workbench & Impact**: Launch `docker compose up --build`, open `http://localhost:3000`, inspect `India_demo` / `Bolivia_demo` overlays, and open `docs/results/impact_reports/India_Assam_impact.pdf` + `.gpkg` showing ensemble uncertainty bars.
3. **[1:30–2:15] Operational Replay**: Run `docker compose --profile replay run --rm replay` (or `POST /service/replay`) to replay `India_demo`, `Bolivia_demo`, and `Spain_demo` in `1.32–2.12 s`/chip (`3.001 h` from S1 acquisition).
4. **[2:15–3:00] Stress-Test with `echo-c`**: Run `python -c "from echo_c import apply_sar_corruption; ..."` to demonstrate how `speckle_enl`, `striping`, and `partial_nodata` degrade detectors across severities 1–5.
