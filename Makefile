PYTHON ?= .venv/bin/python
CLI ?= .venv/bin/echo-sar

.PHONY: test lint typecheck reproduce reproduce-v2 figures readme benchmark clean-results

lint:
	ruff check .
	ruff format --check .

typecheck:
	.venv/bin/mypy packages/echo_sar_core/src packages/echo_sar_analysis/src packages/echo_sar_api/src

test:
	$(PYTHON) -m pytest --no-cov -q

benchmark:
	$(PYTHON) scripts/benchmark_methods.py

reproduce:
	@echo "=== ECHO-SAR Reproducible Pipeline ==="
	bash scripts/ingest_demo.sh
	$(CLI) analyze stats --event India_demo
	$(CLI) validate run --out-parquet /tmp/repro_m5.parquet --out-md /tmp/repro_M5_RESULTS.md --figures-dir /tmp/repro_figs
	$(CLI) research run --config configs/m6_research.yaml
	$(PYTHON) scripts/make_figures.py
	$(PYTHON) -c "from pathlib import Path; assert Path('docs/results/m5_results.parquet').read_bytes() == Path('/tmp/repro_m5.parquet').read_bytes(), 'M5 Parquet mismatch!'; print('Parquet byte-identical reproduction verified.')"
	$(PYTHON) -m pytest --no-cov -q
	@echo "=== make reproduce PASSED ==="

reproduce-v2:
	@echo "=== ECHO-SAR v2.0.0 Reproducible Verification ==="
	$(PYTHON) -m benchmarks.echo_bench.leaderboard
	$(PYTHON) scripts/build_paper_pdf.py
	$(PYTHON) -m pytest --no-cov -q
	@echo "=== make reproduce-v2 PASSED ==="

figures:
	$(PYTHON) scripts/make_figures_v2.py

readme:
	$(PYTHON) scripts/build_readme.py
