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

### Decision 2026-12-17: every proposal option in the Python reference

The user: SIOT ports the C code from this Python reference, and OTA tuning can only switch on what the firmware has,
so every option in the CM4 proposal and OTA rev 20 must be here, even if off at first. Added (all off by default):
pre-event cap (`gate.cap_mult`, `cap_entry_frames`, `latch_pre_event()`), float32 gate / droop / cap / binning,
ncrest as the only learning veto, Set M raw and NC histograms with `t_nc`, R and the `dsd_raw` switch (`cm4_dsd.py`,
`setm.*`), and the debug_info NC-block counters. R's rate and seeding are provisional (rev 20 leaves them to
simulation).

### Round 9 (2026-12-17, Codex `codex review --uncommitted`, proposal completion)

- [P2] Clips shorter than one frame returned results without the `dsd__*` keys and the new counters. **Fixed:**
  same keys as a run with frames; test.
- [P2] With `force_learn_all` / `learn_during_rain`, `veto_g0_subframe_count` counted detector flags although those
  subframes were learned. **Fixed:** counts the subframes kept out of learning; test (fails on the old rule).
- [P3] `no_learn_run_max` ignored replenishment. **Fixed:** same condition as `frames_since_noise_update`; test
  (fails on the old rule).

### Round 10 (2026-12-17, `/code-review high` on the uncommitted change, separate agent)

- [important] G0 accepted the cap, `k_post`, `stale_k` and a non-default `warmup_crest`, which firmware Set B cannot
  carry in mode 0 (proposal "Validation", encoder rev 20). **Fixed:** mode-0 rules as the encoder's (droop allowed);
  the cap is ncrest-only; cap tests moved to the ncrest gate; 6 rejection cases.
- [important] The raa reference wrapper swaps `band_noise_processor.BandNoiseEstimator`, so its gated runs were
  labelled from the plain config (`legacy`). **Fixed:** `cm4_setting = "custom"` when the estimator class was
  replaced; test.

### Round 11 (2026-12-17, Codex `codex review --uncommitted`, after rounds 9 and 10)

- [P1] The raw histogram's input was the HPF path's band sum with the droop removed; firmware bins the unfiltered
  frame. **Fixed:** `drop_energy_level` = Σ|FFT| of the input frame on the legacy bins (as the legacy emulator); test.
  On a field clip it is a median 1.31x the HPF-path sum.
- [P2] Set M values off the OTA grids passed validation. **Fixed:** 0.005 / 0.1 grid checks; 4 cases.
- Its other findings are in the untracked `backend/` folder (separate PR).

### Round 12 (2026-12-17, Codex `codex review --uncommitted`, after round 11)

No findings in this change (findings only in the untracked `backend/` folder).

### Round 13 (2026-12-17, `/code-review high` on the uncommitted change after round 12, separate agent)

- [important] The label compared non-Set-B fields with plain `!=`: a numpy-array value (e.g. `det.rain_bands_hz`)
  crashed `run()`, and a list equal to the default tuple (JSON / YAML configs) gave `"custom"`. **Fixed:** compare
  by value (sequences element-wise, dataclasses by field); 4 cases.

### Round 14 (2026-12-17, Codex `codex review --uncommitted`, after round 13)

No findings in this change (findings only in the untracked `backend/` folder).

### Change 2026-12-17: crest signal and noise reference (raa handoff `HANDOFF_2026-12-17_hpf_crest_signal.md`)

`gate.crest_signal` ("bpf" / "hpf") and `gate.crest_noise_ref` ("band" / "none" / "fixed" / "ratio", `crest_k`,
`ratio_alpha`), ported from raa `cm4_gated_noise.py` @ `fd39658`; defaults keep rev 20 behaviour. The handoff's
`defer_last` clause is not ported (raa-only option). Parity: all 38 schemes of raa's `hpf_crest`, `hpf_ratio`,
`hpf_ratio_hi`, `hpf_plain` sets on 45 field clips: float64 exact; float32 37 within the handoff's bar, `hpfR2.6` with
2 of 39,240 subframe decisions flipped at the threshold (float32 ratio, -0.17 % on one clip).

### Round 15 (2026-12-17, Codex `codex review --uncommitted`, crest options)

- [P2] `crest_signal` "hpf" with the HPF off (`hp_cutoff_hz` 0) silently took the crest on raw audio. **Fixed:**
  rejected in `validate()`; test.
- [P2] The ratio EMAs re-seeded while `EMA_b` was 0, so after digital silence the first non-silent subframe had full
  weight. **Fixed:** explicit `r_seeded` flag, as the handoff's text ("on the first one"); test. The raa reference
  re-seeds; the two differ only when the first learned subframes are exact zeros. The 20 ratio schemes still equal
  the reference exactly in float64.

### Round 16 (2026-12-17, `/code-review high` on the crest change, separate agent)

No important findings.

### Round 17 (2026-12-17, Codex `codex review --uncommitted`, after round 15)

No findings in this change (findings only in the untracked `backend/` folder).

### Note 2026-12-17: rain_anomaly_analysis follow-up on PR #12 (`e67384f`)

Gist of raa's reply (pasted by the user): float32 gives bit-identical mm/h on all 12,715 primary-cohort field clips
for legacy, the band-pass first setting and the HPF crest 3.7 with `stale_k` 0 (raa field runs were already float32);
an independent HPF-crest spot check matches (masks, `N_E` exact); `CM4_FIRST_SETTING` stays until the proposal agrees
the HPF crest; Set M `r_alpha` / seeding stay provisional pending a raa sweep. Open point sent back: OTA rev 20 Set B
has no field selecting the crest signal (nor `crest_noise_ref`, `crest_k`, `ratio_alpha`), so the HPF crest needs a
new field or a hardcoded firmware change.
Decision back from raa (user, same day): no new field, OTA rev 20 unchanged; firmware ncrest takes the crest on the
HPF output only (`crest_signal` "hpf"), `crest_noise_ref` "band" only; "bpf" and the other noise references stay in
Python, marked not in firmware. `CM4_FIRST_SETTING` moves (hpf, `crest_c` 3.7, `stale_k` 0) after the proposal update;
then regenerate golden vectors and the docs' Set B table.

### Change 2026-12-17: first setting moved to the HPF crest (approved; raa request, Codex 63.6)

`CM4_FIRST_SETTING` = ncrest on the HPF output, band N, `crest_c` 3.7, `warmup_crest` 3.4, `stale_k` 0, `k_post` 3,
q 0.45, droop on. The old setting (BPF 2.4, `stale_k` 4) stays as `CM4_FIRST_SETTING_BPF`, label
`first_setting_bpf`. New golden `band_noise_first_setting_golden.npz` (both settings, synthetic clip): float64 from the
raa reference @ `6be3651`, float32 = apt firmware precision (mask / `N_sub` / `N_E` / gain equal to the reference's
float32 run; magnitudes within 3e-7, reference droop is float64). Gate unit tests keep the BPF fixture. raa
`hpf_check` set on 45 field clips: float64 exact in all 6 schemes; float32 masks and `N_E` exact, `M_clean_fft`
within 4.5e-7; float32 vs float64 decision flips 0 of 39,240 per scheme (threshold boundary). `stale_k` 4 vs 0 give
identical outputs at crest 3.7 on the golden clip, as raa found; the label tells them apart.

### Round 18 (2026-12-17, Codex `codex review --uncommitted`, first-setting move)

No actionable findings.

### Change 2026-12-18: C-port acceptance set with the firmware filter start (raa review)

raa found (1) the golden vectors used Python's seeded filter start, while firmware zeroes the filters after a reset;
(2) the docs' field figure 0.910 was the empty-estimator replay. Both checked and correct. Added
`band_noise_fw_start_golden.npz` (first setting and legacy, float32, `fw_zero_filter_state` True) as the C-port
acceptance set, with the raa reference's runs: float64 exact, float32 masks / `N_sub` / `N_E` / gain exact, magnitudes
within 3e-7. On the test clip the start changes only frames 0-1 and no learning decision. `fw_zero_filter_state` no
longer turns the label to `custom` (a firmware-fidelity option, like dtype). Docs now give 0.888 (estimator running;
BPF 0.872, today 0.843; raa `score_hpf_check_warm.md` @ `db94d14`).

### Round 19 (2026-12-18, Codex `codex review --uncommitted`, firmware-start acceptance set)

No findings in this change (one finding in the untracked `backend/` folder, for the separate PR).

### Parity checks run alongside (not in the test suite)

45 field clips (30 ds36 rain, 15 ds36 gust; rain_anomaly_analysis `p1/splits.csv`), firmware params (float32,
hop 512), all fields compared (`M_band_fft`, `M_clean_fft`, `N_sub`, `N_E`, `rain_submask`, `fft_rain_frame`,
`M_clean`, `G_mag`, `subE`, `E_band`). All bit-identical:
- the plain default and `CM4_LEGACY` vs `origin/main` defaults;
- this branch vs the reference in 9 configurations (first setting, first setting via preset, legacy + droop,
  adaptive hold, minimum tracking, W 4 / rank 3 with guard off, beta 0.9, `fw_zero_filter_state`);
- the reference run on this branch vs the reference on `origin/main` (7 configurations);
- `ADAPTIVE_B` and `MINTRACK_B` (encoder) vs the reference as evaluated (`k_post` 2, `k_min` 1).
- After the proposal completion (same 45 clips): in float64 the branch equals the reference exactly in 9
  configurations, including cap x4 and cap x2 with adaptive hold (the cap changed the estimate on 24 and 33 clips).
  In float32 masks, estimates and gains equal the reference; droop-corrected magnitudes differ by at most 4.5e-7
  (float32 droop factor). Legacy (preset and default) still equals `origin/main` in float32 and float64.
