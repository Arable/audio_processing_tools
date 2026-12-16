# Rain detector regression tests

This fast suite uses deterministic synthetic audio and requires no database,
local audio cache, or DVC data. Run it from the repository root:

```bash
pytest tests/edge/rain_detection
```

The large field-data evaluations, tuning, and notebooks remain in
`rain_anomaly_analysis`. Those measure statistical performance; this suite
protects deterministic behavior and batch/streaming parity on every code
change. The CM7 parameters in `conftest.py` match NCL release 2
(`td_gate_threshold=3.7`, `new_rain_mode3_flux_min=3.5`,
`clip_rain_min_frames=2`), the code defaults since 2026-12-16 and the set in
noisecl Release-2.2.204.14 (firmware bundles 2.2.0.16 / 2.2.4.16). The larger
harness's golden baselines still use release 1 (`trial_params3`/`manual-v3`). `conftest.py` uses
`q = 0.30`; firmware uses 0.25. See `docs/rain_detection_ncl.md`.
