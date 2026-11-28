# Ethics, Dual-Use, & Limitations

1. **Misinterpretation Risk**: Automated SAR flood masks are decision-support artifacts, not ground-truth inundation surveys. High commission errors on dark arid soils (`Pakistan_43105`) or radar shadows can misdirect emergency resources; high omission errors under flooded vegetation can under-report severe flooding.
2. **Weak-Label Caveats**: Weakly supervised labels (`WEAK` flag in E8) inherit optical cloud/boundary artifacts; metrics against weak labels must never be equated with hand-labeled ground truth.
3. **Uncertainty & Conformal Shift**: Split-conformal coverage guarantees (`90%` in-distribution) **fail under cross-event distribution shift** (`61.24%` on `Bolivia_demo` in E11). Always inspect the uncertainty/ensemble-agreement layer before acting on a mask.
4. **Dual-Use**: Maritime vessel detection (M9) and high-resolution change detection have dual-use surveillance implications; ECHO-SAR restricts its scope to open, non-commercial scientific research using public Copernicus/NASA data under their respective open-access licenses (`DATA_LICENSES.md`).
