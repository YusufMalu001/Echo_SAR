#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible ingestion & verification for all 5 ECHO-SAR demo events.
# Usage: ./scripts/ingest_demo.sh

PYTHON="${PYTHON:-.venv/bin/python}"
CLI="${CLI:-.venv/bin/echo-sar}"

EVENTS=(
  "India_demo:India_1050276"
  "Pakistan_demo:Pakistan_43105"
  "Bolivia_demo:Bolivia_129334"
  "Ghana_demo:Ghana_895194"
  "Spain_demo:Spain_1199913"
)

for entry in "${EVENTS[@]}"; do
  event="${entry%%:*}"
  chip="${entry##*:}"
  manifest="manifests/${event}.json"
  echo "=== Ingesting ${event} (${chip}) ==="
  "$CLI" ingest manifest \
    --event-name "$event" \
    --out-path "$manifest" \
    --data-dir data \
    --sen1floods11-chip "$chip"
  "$CLI" ingest validate "$manifest" --base-dir data
done

echo "All 5 demo event manifests ingested and verified."
