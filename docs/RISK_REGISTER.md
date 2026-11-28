# ECHO-SAR Risk Register

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| **R1** | **CDSE / ASF / GCS rate limits or download failures** | Medium | High | Cache demo subset locally with DVC + SHA-256 manifests; enforce 3-attempt retry; trigger documented `SYNTHETIC` SAR generator fallback if unreachable. |
| **R2** | **Orbit / incidence-angle mismatch in bi-temporal pairs** | Medium | High | Filter STAC queries by matching `orbit_direction` and `rel_orbit_num` before pairing; log orbit metadata in `SceneManifest` and flag mismatches in `ValidationReport`. |
| **R3** | **Laptop CPU budget exceeded (>15 min) on NLM or U-Net** | Medium | Medium | Benchmark on 512x512 demo chips first; vectorize NLM / restrict search window; cap U-Net to lightweight 16-channel encoder-decoder on demo subset. |
| **R4** | **Sen1Floods11 default $\sigma^0$ vs. $\gamma^0$ RTC domain gap** | High | Medium | Explicitly test preprocessing sensitivity in `E3`/`E4`; never mix unharmonized $\sigma^0$ and $\gamma^0$ chips in the same training/eval split without logging. |
| **R5** | **HAND masking suppresses true upland/pluvial floods** | Medium | High | Sweep HAND thresholds (5–30 m) in `E8` with hard `<=2%` omission-increase constraint; always report unmasked vs. masked metrics side-by-side. |
| **R6** | **Conformal Risk Control (CRC) inflates flood area under shift** | High | Medium | Report both empirical omission risk AND excess predicted area (%) in `E11`/`E12`; reject source-only CRC if excess area >25%. |
| **R7** | **Credential leakage in `.env` or scripts** | Low | Critical | Keep `.env` gitignored, provide `.env.example`, enable `detect-private-key` in `.pre-commit-config.yaml`. |
