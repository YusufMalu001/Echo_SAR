# ECHO-SAR

Reproducible SAR (Sentinel-1) geospatial analytics and change-detection research platform.
First research track: **flood extent mapping**.

## Repository Structure
- `packages/echo_sar_core` — Core SAR processing, flood-mapping algorithms, and `echo-sar` Typer CLI
- `packages/echo_sar_analysis` — Experiment runners, metrics, and statistical evaluation
- `packages/echo_sar_api` — FastAPI backend
- `packages/echo_sar_web` — Next.js frontend
- `configs/` — YAML experiment configurations
- `data/` — Local/DVC-tracked datasets (gitignored)
- `docs/` — Architecture decisions (`DECISIONS.md`), verified sources (`SOURCES.md`), milestone reports (`milestones/`)
- `experiments/` — Experiment plan (`PLAN.md`) and timestamped run outputs
- `scripts/` — Utility and data-manifest scripts
- `tests/` — Test suite

## Quickstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
pip install -e packages/echo_sar_core -e packages/echo_sar_analysis -e packages/echo_sar_api
echo-sar --help
pytest
```
