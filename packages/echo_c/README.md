# ECHO-C: SAR Corruption Benchmark (`echo-c`)

Parameterized Sentinel-1 SAR degradations at severity levels `1..5` for robustness evaluation:
1. `speckle_enl`: multiplicative Gamma speckle (`ENL = 8, 4, 2, 1.5, 1.0`)
2. `radiometric_offset`: calibration offset (`±1.0` to `±3.0` dB)
3. `incidence_shift`: incidence-angle backscatter cosine shift (`2` to `10` deg)
4. `misregistration`: spatial shift (`1` to `5` px)
5. `striping`: periodic azimuth/range banding (`1.0` to `5.0` dB)
6. `partial_nodata`: swath-gap NaN dropout (`5%` to `40%`)
7. `polarization_dropout`: VH channel dropout (`20%` to `100%`)

```python
from echo_c import apply_sar_corruption, CORRUPTION_TYPES
vv_c, vh_c = apply_sar_corruption(vv_db, vh_db, "speckle_enl", severity=3, seed=42)
```
