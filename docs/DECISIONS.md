# Architecture & Engineering Decisions

Log every non-trivial or ambiguous decision here using the format:
**Date** | **Decision** | **Options Considered** | **Choice** | **Reason**

---

## 2026-11-28 — Repository Root & Monorepo Package Layout
- **Options Considered**:
  1. Nest a new `echo-sar/` directory inside `/home/yusuf/Desktop/Echo_SAR/`.
  2. Use `/home/yusuf/Desktop/Echo_SAR/` directly as the monorepo root with `packages/echo_sar_core`, `packages/echo_sar_analysis`, `packages/echo_sar_api`, `packages/echo_sar_web`.
- **Choice**: Option 2 (`/home/yusuf/Desktop/Echo_SAR/` as monorepo root with `packages/`).
- **Reason**: `/home/yusuf/Desktop/Echo_SAR/.git` is already initialized with `origin` pointing to `https://github.com/YusufMalu001/Echo_SAR`. Using it directly avoids nested repo roots while keeping all four packages cleanly separated under `packages/` with `src/` layouts.

## 2026-11-28 — Dependency Pinning Mechanism
- **Options Considered**:
  1. `uv.lock` (`uv` not currently installed on host).
  2. `pip-tools` / `requirements.lock` generated from `.venv` (`pip freeze`) alongside `pyproject.toml`.
- **Choice**: Option 2 (`pyproject.toml` + pinned `requirements.lock`).
- **Reason**: `python3 -m venv` and `pip` are available locally without requiring external `uv` installation; `requirements.lock` provides deterministic pinned versions for local and CI environments.
