# ECHO-Bench v2.0.0 Leaderboard

| Submission | Family | Sen1Floods11 Event IoU | Event F1 | Boundary F1 (2 px) | ECHO-C Mean IoU | Status |
|---|---|---|---|---|---|---|
| `static_db+none` | Classical | 0.5021 | 0.6419 | 0.3768 | 0.3954 | EVALUATED |
| `otsu+none` | Classical | 0.2742 | 0.4104 | 0.2727 | 0.2752 | EVALUATED |
| `otsu+refined_lee` | Classical | 0.2722 | 0.4078 | 0.2908 | 0.2752 | EVALUATED |
| `otsu+gamma_map` | Classical | 0.2598 | 0.3907 | 0.2978 | 0.2752 | EVALUATED |
| `kittler_illingworth+gamma_map` | Classical | 0.3521 | 0.4901 | 0.3469 | 0.2805 | EVALUATED |
| `hsba+refined_lee` | Classical | 0.3409 | 0.4804 | 0.3477 | 0.2805 | EVALUATED |
| `hsba+refined_lee+terrain` | Classical | 0.2313 | 0.3474 | 0.3054 | 0.2805 | EVALUATED |
| `GBDT (13 physics features, M11)` | Tree (GBDT) | OOD/Multi-class (UsF Open=0.3793) | UsF Open=0.5500 | N/A | 0.4823 | EVALUATED |
| `MultiClassFloodUNet (13 ch, Tier A CPU, M11)` | CNN | OOD/Multi-class (UsF=0.0000) | 0.0000 | N/A | 0.0106 | EVALUATED (Tier A) |
| `Temporal HMM / BOCPD (M12)` | Temporal | PENDING | PENDING | PENDING | PENDING | PENDING |
| `Geospatial Foundation Models (M13, Tier B GPU)` | Foundation Model | PENDING | PENDING | PENDING | PENDING | PENDING (Tier B) |
