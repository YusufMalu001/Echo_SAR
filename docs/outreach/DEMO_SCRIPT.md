# ECHO-SAR 3-Minute Demo Recording Script

- **0:00–0:30**: Run `docker compose up` and open `http://localhost:3000`. Show the 5 ingested global flood events (`India_demo`, `Pakistan_demo`, `Bolivia_demo`, `Ghana_demo`, `Spain_demo`).
- **0:30–1:15**: Select `India_demo`, switch between `VH`, `VV`, and `VH/VV`, toggle `Refined Lee (5x5)` vs `Unfiltered` in the swipe slider, and inspect metadata.
- **1:15–2:00**: Select 4 algorithms in the Comparison Panel (`otsu`, `hsba`, `gmm_mrf`, `log_ratio_otsu`) to view scene-level IoU/F1/Boundary F1; click "Review Uncertain Areas".
- **2:00–2:45**: Click **Run Detection** (`hsba`), watch live SSE progress (`QUEUED -> RUNNING -> SUCCEEDED`), and download GeoJSON polygons, GeoTIFF mask, and PDF technical report.
- **2:45–3:00**: Show `make reproduce` passing in terminal with byte-identical Parquet verification.
