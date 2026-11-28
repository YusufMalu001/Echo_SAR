# Model Card — `SmallFloodUNet` (E12)

- **Architecture**: 2-level encoder-decoder U-Net (`16` base channels, `Dropout2d(0.2)` for MC-Dropout), 2-channel input `(VV, VH)` normalized dB.
- **Intended Use**: CPU-feasible learned baseline for LOEO comparison against classical SAR flood algorithms.
- **Training Data**: 4 Sen1Floods11 demo events (`India_demo`, `Pakistan_demo`, `Ghana_demo`, `Spain_demo`), `12` epochs, `2.823s` on CPU.
- **Evaluated Performance (`Bolivia_demo` held out)**: `IoU = 0.1241`, `F1 = 0.2208`, `Boundary F1 = 0.1973` (vs. classical `kittler_illingworth + gamma_map` `IoU = 0.8425`).
- **Out-of-Scope / Limitations**: Not intended for operational flood response; severely undertrained on 4 chips and degrades under geographic domain shift.
