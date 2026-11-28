# Quickstart Tutorial

1. Ingest and SHA-256-verify the 5 demo events:
   ```bash
   bash scripts/ingest_demo.sh
   ```
2. Run M3 signal statistics on `India_demo`:
   ```bash
   echo-sar analyze stats --event India_demo
   ```
3. Run M5 validation & LOEO:
   ```bash
   echo-sar validate run
   ```
4. Run M6 differentiating research suite:
   ```bash
   echo-sar research run --config configs/m6_research.yaml
   ```
5. Reproduce everything end-to-end:
   ```bash
   make reproduce
   ```
