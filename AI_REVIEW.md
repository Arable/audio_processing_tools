# AI review rounds

Automated review rounds for this repo's PRs, newest PR last. Each entry gives the reviewer, the target, the gist of
each finding and what was done. Full reviewer output is not kept here.

## CM4 noise-learning gate (branch `vo/cm4-noise-gate`)

Port of rain_anomaly_analysis `scripts/rain_measurement/cm4_noise_gate/cm4_gated_noise.py` @ `5b6feee` into
`BandNoiseEstimator`, with the firmware first setting (OTA 0x0210 rev 20 Set B, CM4 proposal rev 9) as the default
and today's behaviour as `CM4_LEGACY`.

### Round 1 (2026-12-17, Codex `codex review --uncommitted`)

- [P1] Keep legacy behaviour as the default, citing the 2026-12-16 handoff. **Rejected:** superseded by the user's
  decision (2026-12-17) to follow the proposal, whose compiled default is the first setting. The side point that
  overlapping subframes now need `gate.gate_mode="g0"` is true; the error message says so and the PR notes it.
- [P2] Droop correction designed its own HPF from the unclipped cutoff, unlike `_design_hpf()` (crash at Nyquist,
  wrong factors just below it). **Fixed:** same normalised cutoff for both. Reference parity re-run: still exact.
- [P2] The legacy test compared the code with itself. **Fixed:** frozen `origin/main` (`7c15068`) outputs in
  `tests/edge/rain_measurement/data/band_noise_legacy_golden.npz` (float32 and float64); mutation-checked (q, droop,
  filter start, detector hold each break it).

### Round 2 (2026-12-17, Codex `codex review --uncommitted`)

- [P2] Count fields (`k_post`, `k_max`, `mt_win`, `mt_rank`) accepted fractional values and truncated them.
  **Fixed:** they must be integers (numpy integers allowed, bool rejected); 6 validation cases added.
- [P1] A crash in untracked `audio_processing_tools/backend/spectral_features.py`. **Out of scope:** not part of
  this change (the folder is untracked; its disposition is undecided).

### Round 3 (2026-12-17, Codex `codex review --uncommitted`)

No findings in the gate change. Three findings in untracked `audio_processing_tools/backend/` (out of scope, as in
round 2).

### Parity checks run alongside (not in the test suite)

45 field clips (30 ds36 rain, 15 ds36 gust; rain_anomaly_analysis `p1/splits.csv`), firmware params (float32,
hop 512): `CM4_LEGACY` vs `origin/main` defaults, and 9 configurations vs the reference (first setting, first
setting via preset, legacy + droop, adaptive hold, minimum tracking, W 4 / rank 3 with guard off, beta 0.9,
`fw_zero_filter_state`). All fields bit-identical (`M_band_fft`, `M_clean_fft`, `N_sub`, `N_E`, `rain_submask`,
`fft_rain_frame`, `M_clean`, `G_mag`, `subE`, `E_band`).
