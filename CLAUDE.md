# CLAUDE.md — ECHO-SAR Agent & Engineering Guide

## Project Overview
ECHO-SAR is a reproducible SAR (Sentinel-1) geospatial analytics and change-detection research platform.
- First research track: **flood extent mapping**.
- Owner: **Yusuf Malu Bhai Wala** (GitHub: `YusufMalu001`).

## Non-Negotiable Operating Rules
1. **Autonomy**: Do not ask questions. When ambiguous, choose the most defensible option, log it in `docs/DECISIONS.md` (date, options, choice, reason), and continue.
2. **Honesty**: Never fabricate results, metrics, dataset IDs, URLs, API fields, or citations. Every reported number must be produced by code in this repo and traceable to a config + git commit + data manifest hash. Unverified items must be labeled `UNVERIFIED`.
3. **Verify External Facts**: At the start of each milestone, verify API endpoints, collection names, dataset schemas, and licenses against live documentation and record them in `docs/SOURCES.md`.
4. **Reproducibility**: Fixed seeds, pinned dependencies (`requirements.lock`), `Dockerfile`, DVC-tracked data manifests, YAML-configured CLI experiments (`echo-sar ...`), outputs in `experiments/<id>/<timestamp>/` with config, git SHA, `metrics.json`, figures, and logs.
5. **Monorepo Layout**:
   - `packages/echo_sar_core/` — core SAR & flood-mapping algorithms + Typer CLI (`echo-sar`)
   - `packages/echo_sar_analysis/` — experiments, metrics, statistics
   - `packages/echo_sar_api/` — FastAPI service
   - `packages/echo_sar_web/` — Next.js frontend
   - `configs/`, `data/` (gitignored, DVC), `docs/`, `tests/`, `experiments/`, `scripts/`
6. **Engineering Standards**: Python 3.11+, type hints, `ruff`, `mypy` (strict on `echo_sar_core`), `pytest` with `>=85%` coverage on `echo_sar_core`, pre-commit, conventional commits, GitHub Actions CI. Core runs via CLI with no UI and no network when given cached data.
7. **Scale Discipline**: Small data first; demo subset must run end-to-end on a laptop CPU in `<15 minutes`. Log a manifest and size estimate before large downloads.
8. **Milestone Protocol**: Work only in the numbered milestone. Finish with all tests green, `docs/milestones/Mx_REPORT.md`, and git tag `mx-complete`.
9. **Science Protocol**: Write hypothesis, metric, and decision rule in `experiments/PLAN.md` before running any experiment. Report negative results and failure cases with example images.
10. **Security & Data**: Never commit credentials; use `.env` + `.env.example`; respect licenses/rate limits; maintain `DATA_LICENSES.md`.

## Common Commands
- Lint: `ruff check .`
- Format check: `ruff format --check .`
- Type check: `mypy packages/echo_sar_core/src`
- Test + coverage: `pytest`
- CLI: `echo-sar --help`
