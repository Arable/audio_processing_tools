# AI review rounds

Automated review rounds for this repo's PRs, newest PR last. Each entry gives the reviewer, the target, the gist of
each finding and what was done. Full reviewer output is not kept here.

## CM4 noise-learning gate (branch `vo/cm4-noise-gate`)

Port of rain_anomaly_analysis `scripts/rain_measurement/cm4_noise_gate/cm4_gated_noise.py` @ `5b6feee` into
`BandNoiseEstimator`. Final state: defaults = today's behaviour (`CM4_LEGACY`); the firmware first setting (OTA 0x0210
rev 20 Set B compiled default, CM4 proposal rev 9) is the opt-in preset `CM4_FIRST_SETTING`; every result names the
setting that ran (`cm4_setting`). The first commit had the first setting as the default (see round 1 and the
2026-12-17 decision below).

### Round 1 (2026-12-17, Codex `codex review --uncommitted`)

- [P1] Keep legacy behaviour as the default, citing the 2026-12-16 handoff. **Rejected at first** (the user had
  asked to follow the proposal, whose firmware compiled default is the first setting), **then adopted** after the
  2026-12-17 decision below. Its side point (overlapping subframes would need `gate_mode="g0"`) no longer applies to
  the default.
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

### Round 4 (2026-12-17, `/code-review high` on PR #12, separate agent, at `4391280`)

No important findings (nits and pre-existing issues not requested). The out-of-scope `backend/` findings of rounds 2
and 3 go in a separate PR (user decision).

### Decision 2026-12-17: legacy defaults, setting named in every result

Discussed with the user after round 4: whichever set is the default, one group of callers must be explicit (old
scripts meaning "today's firmware", or evaluations of the new logic). Chosen: defaults = today's firmware (what devices
run; old calls unchanged), `CM4_FIRST_SETTING` opt-in, and `results` / `state` `cm4_setting` = `"legacy"` /
`"first_setting"` / `"custom"` (effective Set B values; fields with no effect are ignored) plus `state["cm4_set_b"]`.
rain_anomaly_analysis will validate the new logic through a wrapper that applies the preset and checks the label.
Tests updated (default = frozen pre-gate outputs; label cases); real-clip parity re-run, all exact.

### Round 5 (2026-12-17, Codex `codex review --uncommitted`, legacy-defaults change)

No findings in the change ("consistent with intended behaviour"). Findings again only in untracked `backend/`
(classifier return unpacking, integer frame classes used as a mask, peak fields read from the wrong level): for the
separate PR.

### Self-check after round 5: reference on the new code (2026-12-17)

Running the raa reference on top of this branch (as raa will after a pin move) crashed: the reference subclass sets
`gate`, `inv_h` and `n_sub_prev` on the estimator, which this branch also used (`reset()` called `.reset()` on the
reference's config; its `inv_h` would also have switched this class's droop correction on, applying it twice).
**Fixed:** the estimator's attributes are now `ncrest_gate`, `droop_inv_h`, `gate_n_sub_prev`; regression test
`test_subclass_attribute_names_do_not_collide`. On 45 clips the reference on this branch now equals the reference on
`origin/main` exactly, in all 7 reference configurations.

### Round 6 (2026-12-17, Codex `codex review --uncommitted`, attribute rename)

No findings in the change ("rename appears consistent"). Findings again only in untracked `backend/` (adds: an empty
rain / non-rain frame selection falls back to all frames): for the separate PR.

### Round 7 (2026-12-17, Codex `codex review --base origin/main` on the whole PR at `a13659d`)

No actionable correctness regressions (legacy defaults kept; gate, reset, droop and preset labels covered by tests).

### Round 8 (2026-12-17, `/code-review high` on PR #12 at `a13659d`, separate agent)

- [important] `cm4_setting` compared only the Set B fields, so e.g. `{**CM4_FIRST_SETTING, "force_learn_all": True}`
  or a changed `det.M_db` was still labelled `"first_setting"`; a wrapper's label check would pass on other logic.
  **Fixed:** any non-Set-B estimator or detector field away from its default gives `"custom"` (only `dtype` and the
  detector's derived `fs` / `n_fft` are not compared); 6 label cases added; docs updated.

### Self-check against the proposal's algorithm spec (2026-12-17)

The spec fixes the warm-up hold at 2 subframes when the adaptive hold is on, whatever `k_post` is (as in the
evaluated reference, whose `k_post` default was 2). The port used `k_post`, so the encoder's `ADAPTIVE_B` (`k_post` 1)
held 1 in warm-up. The earlier parity run had passed `k_post=1` to the reference too and missed it. **Fixed:**
`ADAPTIVE_WARMUP_HOLD = 2`; 2 tests. On 45 clips `ADAPTIVE_B` and `MINTRACK_B` now equal the reference as
evaluated (`k_post` 2, `k_min` 1) exactly. First setting unaffected (adaptive hold off).

### Parity checks run alongside (not in the test suite)

45 field clips (30 ds36 rain, 15 ds36 gust; rain_anomaly_analysis `p1/splits.csv`), firmware params (float32,
hop 512), all fields compared (`M_band_fft`, `M_clean_fft`, `N_sub`, `N_E`, `rain_submask`, `fft_rain_frame`,
`M_clean`, `G_mag`, `subE`, `E_band`). All bit-identical:
- the plain default and `CM4_LEGACY` vs `origin/main` defaults;
- this branch vs the reference in 9 configurations (first setting, first setting via preset, legacy + droop,
  adaptive hold, minimum tracking, W 4 / rank 3 with guard off, beta 0.9, `fw_zero_filter_state`);
- the reference run on this branch vs the reference on `origin/main` (7 configurations);
- `ADAPTIVE_B` and `MINTRACK_B` (encoder) vs the reference as evaluated (`k_post` 2, `k_min` 1).
