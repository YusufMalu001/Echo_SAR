# ECHO-Bench v2.0.0

ECHO-Bench is an event-level Sentinel-1 SAR flood benchmark designed to prevent chip-level leakage, near-empty IoU distortion, and over-optimistic i.i.d. uncertainty claims.

- **Splits**: `benchmarks/echo_bench/splits.json`
- **Leaderboard**: [LEADERBOARD.md](file:///home/yusuf/Desktop/Echo_SAR/benchmarks/echo_bench/LEADERBOARD.md)
- **Offline Evaluator**: `python -m benchmarks.echo_bench.evaluate --pred-dir <dir>`
- **Data Card**: [ECHO_BENCH_DATA_CARD.md](file:///home/yusuf/Desktop/Echo_SAR/docs/cards/ECHO_BENCH_DATA_CARD.md)
- **Corruption Suite**: `pip install -e packages/echo_c` (`echo-c 2.0.0`, 7 corruptions × 5 severities)
