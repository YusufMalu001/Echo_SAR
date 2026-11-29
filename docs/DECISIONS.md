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

## 2026-11-28 — Vectorized NumPy/SciPy for Speckle Filters & D8 HAND
- **Options Considered**:
  1. Depend on `numba` + `llvmlite` + `pysheds` (~80 MB extra wheels).
  2. Pure vectorized `numpy` + `scipy` implementations for all speckle filters and D8 flow-accumulation HAND (with optional `pysheds` adapter if installed).
- **Choice**: Option 2 (vectorized `numpy` + `scipy`).
- **Reason**: Keeps `echo_sar_core` lightweight, deterministic, fast in CI, and free of `llvmlite` binary overhead while remaining 100% vectorized on 512x512 chips.

## 2026-11-29 — M10 v2 Metric Policy & OOD Dataset Selection
- **Options Considered**:
  1. Keep v1 chip-mean IoU on 5 demo chips and download monolithic `mmflood.zip` (11.26 GB).
  2. Adopt pooled event-level IoU/F1 as primary, gate chip IoU at `>= 0.5%` positive area (reporting false-alarm $\text{km}^2$ for near-empty chips), archive v1 tables, and use streamable/windowed subsets of `Kuro Siwo` (`CC-BY-4.0`, 24 chips) and `UrbanSARFloods` (`CC-BY-4.0`, 5 windows across 2 events) alongside all 446 `Sen1Floods11` hand-labeled chips.
- **Choice**: Option 2.
- **Reason**: Eliminates near-empty chip IoU collapse (`Pakistan_43105`, `0.1036%` positive), avoids multi-GB monolithic archive downloads on Tier A CPU, and provides real multi-class/urban OOD evaluation.

## 2026-11-29 — M11 Tier A Coherence & WorldCover Stratification
- **Options Considered**:
  1. Download raw Sentinel-1 SLC archives (~5–8 GB/scene) and run SNAP/HyP3 InSAR jobs on Tier A CPU.
  2. Use precomputed Sentinel-1 SLC coherence bands (`sar[0..3]`) from `UrbanSARFloods_v1` alongside live `/vsicurl/` ESA WorldCover 10m v200 tiles on 44 stratified Sen1Floods11 chips (4/event × 11 events).
- **Choice**: Option 2.
- **Reason**: Aligns with M11's Tier A fallback ("use precomputed products") and keeps full E15–E18 re-runnable in under 1 minute on CPU while documenting exact HyP3/SNAP specifications.

## 2026-11-29 — M13-lite Foundation Model Selection & Host Compute Constraint
- **Options Considered**:
  1. Fine-tune `ibm-esa-geospatial/TerraMind-1.0-base` / `small` (`apache-2.0`, native S1+S2+DEM) via `TerraTorch` on a 16 GB T4 GPU.
  2. Document that `TerraMind-1.0-small` is the best-supported S1 foundation model for T4 LoRA/partial fine-tuning, but per M13-lite Rule 1 ("If none is usable, say so in M13_REPORT.md and run only steps 2 and 4"), skip foundation-model fine-tuning because this host has `CUDA available: False` (4-core i7-7600U CPU, `PyTorch 2.15.0+cpu`), and run Steps 2 & 4 (`FloodUNet` vs `static_db`).
- **Choice**: Option 2.
- **Reason**: Honest adherence to compute constraints; 27 ViT fine-tuning runs on a 4-core laptop CPU are infeasible, whereas a properly trained `FloodUNet` (3 seeds × 3 label fractions × 3 held-out events) runs cleanly and reproducibly.
