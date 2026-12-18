# Rain Measurement (CM4)

**Python:** `audio_processing_tools/edge/rain_estimator.py` (`estimate_rain_from_audio`, `rain_regression_model`),
`audio_processing_tools/host_analysis/device_dsd_processing_emulator.py` (`DsdProcessingEmualtor`),
`audio_processing_tools/edge/band_noise_estimator.py` (`BandNoiseEstimator`, `NoiseFrameDetector`),
`audio_processing_tools/edge/band_noise_processor.py` (`BandNoiseEstimatorProcessor`).
**Firmware** (production CM4 source: pluvira, `CM4/`): `disdrometer_legacy.c/.h`, `disdrometer.c`,
`band_noise_dsd.c/.h`, `rain_models.c`, `fft_helper.c`. (mark3-firmware-trunk `master` has the legacy
files but not `band_noise_dsd.c`, which is only on its `band-noise-nc-fixes` branch.)

CM4 measures how much it rains. It runs continuously on 512-sample frames, unlike CM7, which records a
10 s clip once a minute. A per-minute detection decides whether each minute's CM4 measurement counts:
a missed detection drops a correct measurement, and a false detection lets through one that shouldn't be
reported. In current firmware CM4 reads the WRM (RainCL) rain status (`get_rain_status_from_raincl()`);
NCL is a pre-release whose output is stored alongside, and the downstream gating has not been verified
here. See [rain_detection_ncl.md](rain_detection_ncl.md).

Porting conventions (filter state, float32, Python↔C names): [`audio_processing_tools/edge/README.md`](../audio_processing_tools/edge/README.md).

---

## 1. Legacy measurement: band energy → DSD → mm

Per 512-sample frame (11,162 Hz, ~46 ms, no overlap, no window):

1. **FFT magnitude** (`fft_helper_do_fast_fft`: unscaled `arm_rfft_fast_f32` + `arm_cmplx_mag_f32`,
   the same as `np.abs(np.fft.fft(frame))`).
2. **Band energy** `drop_energy_level` = sum of magnitudes over the 400–700 Hz bins.
3. **Binning:** if `drop_energy_level > 0.6`,
   `bin = floor(log(1 + (E − 0.6)·0.6) / log(1.13))`, clipped to 0..31, and that DSD bin is incremented
   (`RAIN_ENERGY_THRESHOLD`, `RAIN_LOG_FACTOR`, `RAIN_LOG_BASE`).
4. **Peak frequency (PFT):** the strongest bin in 100–1500 Hz is tracked; the most frequent peak per
   2 s goes into 30 PFT bins.
5. **FFT energy windows:** two 19-bin windows starting at 300 Hz and 1000 Hz (38 values).

The 100-value histogram (32 DSD + 30 PFT + 38 FFT) is reported each minute. Rain is computed from the
DSD part:

```
energy_i         = ((exp(i·log 1.13) − 1) / 0.6) + 0.6        (reverse binning, bin i)
weighted_dsd_sum = Σ count_i · energy_i                        ("W")
rain             = a·W / (b + c·W),  a = 1.41079931e-03, b = 25.2101903, c = −7.44399129e-06
```

The legacy pipeline's design, assumptions and weaknesses (no windowing, fixed 0.6 threshold, energy per
frame rather than per drop, wind counted as drop energy) are discussed in
[rain_detection_wrm.md](rain_detection_wrm.md) §4 and §9.

### 1.1 Bin edges: firmware vs Python

Firmware computes the bin spacing with integer division (`disdrometer_legacy.h`):

```
DF             = SAMPLING_FREQ / FFT_SAMPLE_LENGTH = 11162 / 512 = 21
FFT_LOW_INDEX  = 400/DF + 1 = 20,   FFT_HIGH_INDEX = 700/DF = 33      → rain band bins 20..33
PFT_LOW_INDEX  = 100/DF + 1 = 5,    PFT_HIGH_INDEX = 1500/DF − 1 = 70
lower window   = 300/DF = 14 .. 32,  upper window = 1000/DF = 47 .. 65
```

`rain_estimator.py` and the DSD emulator used the true spacing, `fs / 512 = 21.80 Hz`, until PR #7. That shifted
more than the rain band:

| | Firmware and Python since PR #7 | Python before PR #7 |
|---|---|---|
| Rain band | 20..33 | 19..32 |
| PFT | 5..70 | 5..66 (`pft_high_idx` = 67, but the slice excluded it) |
| Lower FFT window | 14..32 | 13..31 |
| Upper FFT window | 47..65 | 45..63 |

audio_processing_tools PR #7 (merged 2026-11-30 as `bb0d6d7`) moved all of these to firmware's integer DF
(`firmware_df` / `legacy_band_bins` in `band_noise_estimator.py`), and both reject `fs < n_fft`. Package
version 1.1.0 is the first release with the firmware bins (`bb0d6d7` itself still reported 0.1.0).

The ADSE `dsd_from_raw_audio` cache is keyed by S3 key only, and `dsd_from_audio_keys(reprocess=False)` returns
cached rows as they are. It holds 276,751 rows, written 2023-11 to 2025-06 by `raw-audio-tools`
(`dsd_emulator_version` 0.0.28.dev0 to 1.0.10), whose emulator uses the true spacing. On 2026-11-30 the 77,580 rows
with a rain/no-rain label in `device_audio_rain_classification` were recomputed from the audio with the firmware bins
and rewritten as `dsd_emulator_version` 1.1.0. The other 199,171 rows still have the old bins. Filter on
`dsd_emulator_version` or pass `reprocess=True`. An editable install reports the new version only after a reinstall
(`uv sync`).

On those labelled rows the firmware bins change `weighted_dsd_sum` by ×1.021 on rain clips and ×0.956 on no-rain
clips (pooled), so rain/no-rain separation improves slightly.

Still to do (deferred): the label table holds 78,824 labelled files. Of the 1,244 not yet on firmware bins, 1 has a cached
row and local audio (a file labelled rain in only some segments), 25 have a cached row but no local audio, and 1,218
(mostly recorded in 2025–26) have no cached row at all (1,200 of them with local audio). Also deferred: the 199,171
unlabelled rows.

This should not have a major impact on rain detection evaluation. The detectors (WRM, NCL) are scored on their own
outputs against the labels, and none of them reads this cache. The cache's `weighted_dsd_sum` is used only for rain-amount
cross-checks, e.g. the full-minute check in `rain_anomaly_analysis` `wrm_vs_ncl_detection` and `MINUTE_SCALE` in
`tune_ncl_rain_cost_optuna.py`. There the shift is a few percent, and the old bins slightly overstate rain energy
on no-rain clips.

### 1.2 Emulator vs firmware parity (checked 2026-11-30)

The emulator (`DsdProcessingEmualtor`) was compared with pluvira `origin/master` (`disdrometer_legacy.c/.h`,
`disdrometer.c`, `audio.c`, `fft_helper.c`, `rain_models.c`). For the numbers, a float32 firmware-style path was
run against the float64 emulator on 4,500 labelled clips (2.68M frames). The float64 path reproduces the emulator
exactly.

| Area | Firmware vs emulator | Measured effect |
|---|---|---|
| Log binning | Same formula (`floor(log(1 + (E − 0.6)·0.6) / log 1.13)`, clamped 0..31, only E > 0.6) and same `reverse_binning_func` weights | 54 of 2.68M frames (2e-5) change bin, all from the sample scaling below. Pooled W ×1.00004; no clip changes between rain and no rain |
| Sample scaling | Firmware divides by `INT_MAX_16` = 32767; `pcm_to_float` by 32768 | As above |
| float32 arithmetic | `arm_rfft_fast_f32` + `arm_cmplx_mag_f32`, float32 sums and `logf` vs float64 | No change beyond the scaling: 0 peak indices, 2 of 171,000 FFT-window bytes. Rounding is estimated with a float32 `scipy.fft`, not CMSIS |
| PFT slots | Same rules: 30 slots of 2 s, most frequent peak index, ties go to the lowest index, empty slot = 0. Firmware slots are aligned to GMT seconds and written after the next frame; emulator slots are aligned to the clip start | Moving the slot boundaries by 1 frame (46 ms) changes 1.3% of slots (3.4% on rain clips); by 2 frames, 2.2% (5.6%). The rain model doesn't use PFT |
| Minute alignment | Device minute = GMT tick to tick. `process_audio_file_dsd` runs the emulator with `ts=0`, so its minute and PFT slots start at the recording's first sample, and the row is labelled start + 1 min (end of minute, as in `dsd_raw`). The 3 s rain check in the last 3 s of the minute matches `wait_for_rain` | For a recording that starts on the minute: under 0.3% of a minute's frames, from command delay. 30,367 of the 276,751 cache keys (11%) don't start on the minute; for those the emulator's window and slots are shifted by that offset |

Known differences that don't affect the cached data. `process_audio_file_dsd` trims a recording to 60 s only when
its rounded duration is over 60 s, so a recording of 60.04–60.5 s keeps its extra frames. If its first minute has
rain, the emulator emits a second row from them, labelled start + 2 min. The current cache has none: every key has
exactly one row (276,751 rows, 276,751 keys).

The differences:

- The emulator starts in the raining state, so it always emits the first minute. The device emits a minute only
  after it has detected rain.
- When a dry minute is followed by a completed 3 s check, i.e. a recording that runs past 120 s, the emulator
  emits a row for that check even if it finds no rain; the device uploads nothing for that minute.

**Upload decoding.** Firmware builds the 132-byte `dsd` record `0x1A01`: 32 `uint16` loudness counts, then 30 PFT
bytes at offset 64, then 38 FFT bytes at offset 94 (`SCALE_DSD_HISTOGRAM` is off in `scr.h`). device-data-parser
v1.33.0 (prod) reads exactly that: `u2le` × 32, `u1` × 30, `u1` × 38. These land in `dsd_raw` columns `dsd0..31`,
`pft0..29` and `fft0..37`, the same 100 values the emulator produces. Checked on 3 days of ALS `dsd_raw` (4.3M rows):
counts reach 1,569, so 16 bits are in use, and 2.x firmware has no PFT index above 70 and no FFT byte below 25 (the
empty-bin value). Exceptions:

- Firmware 1.1.0.20 and 1.1.117.23 have FFT bytes below 25 in every row.
- 1.1.0.23 has a PFT index above 70 in about 1 row in 10,000.
- About 0.02% of rows on every build count more frames than a minute holds (up to 2,165 vs 1,308). This is
  probably a late minute switch, giving a record longer than 60 s.

Nothing here needs a code change. The scaling difference is at the 1e-5 level, and `pcm_to_float` is shared with
the CM7 path and its golden baselines.

## 2. Band noise estimation and suppression

A frame-causal noise estimator and suppressor scoped to the primary band, 400–700 Hz, the same band the
DSD energy comes from. It produces a noise-suppressed band magnitude (`M_clean`, `M_clean_fft`) so that
wind and other slowly varying background energy isn't counted as drop energy.

This is a different, narrower module from CM7's spectral noise processor
([rain_detection_ncl.md](rain_detection_ncl.md)), which works across all resonance modes in
400–3500 Hz for frame classification.

**Status** (from reading pluvira `master` source, not observed at runtime).
- *Firmware:* in `disdrometer_process_sample()` CM4 runs `band_noise_dsd_process_frame()` and accumulates
  a second, **noise-cancelled** DSD histogram from `M_clean_fft` (`accumulate_nc_histogram`), next to the
  raw one. It seems not to run on every frame: it is skipped while the audio write pointer is inside the
  scratch area it borrows at the end of the raw-audio buffer (`audio_raw_writep >= BAND_NOISE_SCRATCH_ADDR`),
  until the CM7 model run clears that buffer. Skipped frames add nothing to the noise-cancelled histogram,
  so the noise-cancelled rates may cover less time than the raw one. The estimator is reset at each
  no-rain poll and at the start of each rain-accumulation window (`band_noise_dsd_reset()`).
- *What is reported:* the raw `energy_histogram` is uploaded as the DSD (`add_dsd_sensor_data`). Three
  rain rates go into the rain-classification sensor record (`store_rain_classification_sensor_data`,
  `rain_models.c`): `rain_regression` (raw), `noise_classifier.rain_regression` (noise-cancelled, via
  bins) and `noise_classifier.nc_rain_rate_direct` (noise-cancelled, accumulated `M_clean_fft` without
  binning). The noise-cancelled histogram itself apparently isn't uploaded. Cloud precipitation is
  presumably computed from the raw DSD (not checked).
- *Python:* `BandNoiseEstimator` is standalone. `RainDetectorProcessor` and `estimate_rain_from_audio()`
  don't use it; it is the reference implementation used for parity and offline evaluation.
- *Settings:* Python's defaults are today's firmware (pluvira `master`), the **legacy preset** `CM4_LEGACY`
  in `band_noise_estimator.py`: G0 gate, q 0.30, no droop correction. The CM4 measurement proposal (rev 9)
  changes this in a new firmware whose compiled default is the **first setting**, `CM4_FIRST_SETTING`: the
  ncrest learning gate on the high-pass crest (section 2.2.1; `crest_c` 3.7, stale guard off, approved
  2026-12-17), q 0.45, `k_post` 3 and HPF droop correction; the legacy preset stays
  selectable by one OTA Set B command (0x0210 rev 20). In Python the new logic runs only when asked for:
  pass `CM4_FIRST_SETTING` (or set `gate.*` / `setm.*` fields; every option the proposal defines is here, off by
  default, so it can be ported and switched on by OTA). Every `BandNoiseEstimatorProcessor` result names what
  ran in `cm4_setting`: `"legacy"`, `"first_setting"` or `"first_setting_bpf"` (`CM4_FIRST_SETTING_BPF`, the
  first setting before 2026-12-17: band-pass crest 2.4, `stale_k` 4; a historical regression fixture, not in
  firmware) when the Set B values equal that preset and every other setting is at its default (precision aside),
  otherwise `"custom"`. The state also holds the Set B values
  (`cm4_set_b`). The Python default moves to the first setting when that firmware ships.

### 2.1 Frame decision (`NoiseFrameDetector`)

Before noise learning, each frame's four 128-sample subframes are classified as rain or not, so only
non-rain energy feeds the noise estimate. Either of two triggers marks rain:

1. **FFT domain (whole frame):** total rain-band power jumps by ≥ `M_db` (6 dB) **and** the primary
   band (450–650 Hz) by ≥ `N_db` (3 dB) against the previous frame → all four subframes are rain.
2. **Time domain (per subframe, preferred):** the primary-band level rises by ≥ `band_rise_db` (6 dB)
   **and** exceeds the concurrent rise in broadband (high-pass) loudness by ≥ `excess_rise_db` (3 dB).
   A narrowband jump relative to broadband energy separates an impact (which excites the resonance)
   from wind (which raises everything together). A `k_subframes` hold (2) extends the mask over decay
   tails. Working on 128-sample subframes (~11.5 ms) is fine enough to catch individual impacts. The
   assumption can break down for strong gusts that happen to excite the fundamental mode
   preferentially.

The rain bands summed for trigger 1 are the five CM7 mode bands (450–650, 800–1050, 1500–1800,
2350–2550, 3150–3350 Hz), combined into one value: this is a rain/no-rain gate, not a per-band noise
estimate. Two legacy triggers (`use_dE_over_Ehpf`, `use_D_trigger`) exist but are off.

This mask (called G0) decides learning in the legacy preset (the default). In the first setting the ncrest
gate of section 2.2.1 decides instead; G0 still runs and still gives `fft_rain_frame`.

The whole-frame flag `fft_rain_frame` acts through this learning mask and, only when the optional
`smooth_N_E` is on, also picks the wet or dry attack rate of the `N_E` smoothing
(`band_noise_estimator.py`, `is_raining`). `smooth_N_E` is off by default and in firmware (`N_E = N_E_raw`),
so there a change in the rain-frame fraction is not by itself a change in measured rain.

### 2.2 Noise learning

- Non-rain subframe energies go into a ring buffer of length `W` (30). A subframe is only learned if
  it isn't masked as rain (unless `learn_during_rain` / `force_learn_all` are set, for experiments).
- After `W_min` (10) valid entries, the noise estimate is the `q`-quantile (0.30; first setting 0.45) of the buffer,
  optionally EMA-smoothed with `ema_alpha`. The default `ema_alpha = 1.0` means no smoothing.
- **TTL:** entries older than `noise_buffer_ttl_frames` (200) expire, so the estimate can't stay pinned
  to stale contents during long rain.
- **Replenishment** (off by default): if a frame has no non-rain subframes and the buffer isn't full,
  `noise_replenish_from_all_subframes` pushes a low quantile (`noise_replenish_q` 0.20) of all subframes.
  The effective quantile drifts toward the replenish quantile when this fires and back toward `q` in
  normal learning (`noise_q_replenish_alpha` 0.2, `noise_q_normal_alpha` 0.1).

### 2.2.1 Learning gate (`NoiseGateConfig`, `gate.*`)

`gate_mode` picks which subframes are learned: `"g0"` (0) is section 2.1's mask; `"ncrest"` (1) is a
noise-referenced crest test on the 350 Hz high-pass output (firmware; `crest_signal`, below). Per 256-sample window (2 subframes, hop
128, including the window that straddles the previous frame), with `N = sqrt(N_sub / 128)` from the
**previous** frame's estimate:

```
ncrest^2 = max|x|^2 / (mean x^2 − 2·N·mean x + N^2)      flagged if ncrest > crest_c (3.7)
```

- **Warm-up** (`N = 0`): flagged if the plain crest `max|x| / rms(x)` > `warmup_crest` (3.4).
- **Stale-floor guard** (off in the first setting, `stale_k` 0): when the smallest of the last 8 subframe energies
  is above `stale_k` × `N_sub`, a window also needs plain crest > `warmup_crest`. At `crest_c` 3.7, `stale_k` 4
  and 0 gave identical results on every raa test; the guard can still bind in principle, so the C port keeps the
  mean cross-term in the formula above.
- A flagged window keeps its 2 subframes and the next `k_post` (3) out of learning, carried into the next
  frame. Decisions are made once per frame: the straddling window can veto only this frame's subframes.
- Options, off in the first setting:
  - adaptive hold (`hold_db_per_sub`, `k_max` ≤ 4; `k_post` is then the minimum hold; in warm-up the hold is a
    fixed 2 subframes);
  - minimum tracking (`mt_db`, `mt_win` 4/6/8, `mt_rank` 1–3);
  - **pre-event cap** (`cap_mult`, 0 = off, firmware 2, 4, …, 14): `N_eff = min(N_raw, cap_mult × N_pre)`, where
    `N_pre` is the estimate at the end of the event-entry check. `N_eff` feeds the gain and is the next frame's floor;
    the buffer is unchanged. `N_pre` is latched once per event and cleared by a full reset; `N_pre = 0` at entry
    means no cap for that event. Offline, `cap_entry_frames` (65 = 3 s) frames after a reset stand in for the entry
    check; streaming code can set it to 0 and call `latch_pre_event()`.
- In G0 mode every ncrest-only field must be off (`crest_c` None, `k_post` 0, `stale_k` 0, `warmup_crest` 3.4, no
  adaptive hold, minimum tracking or cap, crest options at their defaults), as firmware Set B requires; droop
  correction is allowed in either mode.
- **Crest signal and noise reference** (not OTA fields). Decided 2026-12-17 (raa, user): **firmware's ncrest mode
  takes the crest on the high-pass output only** (`crest_signal` `"hpf"`, `crest_noise_ref` `"band"`); Set B
  `crest_c` and `warmup_crest` refer to that crest, and OTA rev 20 is unchanged. The other values stay in Python,
  opt-in, **not in firmware**:
  - `crest_signal`: `"hpf"` takes the crest terms on the 350 Hz high-pass output, the signal CM7's TD crest uses
    (firmware, first setting). `"bpf"` (the field default, so G0 and old configs are unchanged) takes them on the
    400–700 Hz band-pass output: kept for history (`CM4_FIRST_SETTING_BPF`) and raa parity, not in firmware. The ncrest test, the warm-up crest and the stale guard's crest
    use it; the stale-floor energy test, adaptive-hold distance, minimum tracking, cap and buffer stay on band-pass
    energies.
  - `crest_noise_ref` sets `N²` in the crest formula: `"band"` (default, firmware) `N_sub`; not in firmware: `"none"` no noise term (plain crest
    at `crest_c`); `"fixed"` `N_sub × crest_k`; `"ratio"` `N_sub × r`, `r = EMA_h / EMA_b` of the learned
    subframes' high-pass / band-pass energies (weight `ratio_alpha`, default 1/30; only the first learned subframe
    seeds them; used from the next frame; `r = 1` while `EMA_b` is 0; cleared by a full reset). `"fixed"` and
    `"ratio"` need `"hpf"`, and `"hpf"` needs the high-pass filter. The raa reference re-seeds while `EMA_b` is 0;
    the two differ only when the first learned subframes are exact digital silence.
  - First setting (approved 2026-12-17): `"hpf"`, `"band"`, `crest_c` 3.7, `stale_k` 0, the rest unchanged. Field wet
    hours 0.888 of gated WRM with the estimator running, against 0.872 with the band-pass crest and 0.843 today
    (rain_anomaly_analysis `score_hpf_check_warm.md`, `db94d14`, 12,715 clips; 0.910 is the replay from an empty
    estimator). OTA rev
    20 Set B bytes of the first setting (raa encoder `c7dcaf8`): `00 02 10 42 21 5A C3 9B C0 16 40 01 00 87`
    (`crest_c` code 270, `stale_k` code 0, `warmup_crest` code 240).
  - **C-port acceptance vectors:** `tests/edge/rain_measurement/data/band_noise_fw_start_golden.npz`: the first
    setting and the legacy preset, float32, firmware filter start (`fw_zero_filter_state` True), on the synthetic
    test clip. float32 = apt's firmware-precision outputs; the file also holds the raa reference's float32 and float64
    runs (float64 equal to apt exactly; float32 masks, `N_sub`, `N_E` and gain equal, magnitudes within 3e-7).
  - Python-reference parity vectors: `band_noise_first_setting_golden.npz` (first setting and the BPF fixture, Python
    filter start).
- In ncrest mode the gate's mask is the only learning veto: `force_learn_all`, `learn_during_rain` and replenishment
  are refused by `validate()`.
- Each frame reports why subframes were kept out (`veto_crest` / `veto_hold` / `veto_mt`, disjoint, OR = the mask),
  whether the stale guard was on (`stale`), the floor it used (`n_sub_prev`), and the cap's `N_sub_raw` and
  `cap_active`.

**Precision.** The gate, the droop table and the droop factor run in the estimator's dtype: float32 as in firmware,
float64 to reproduce the evaluated reference. Comparisons are strict, in the spec's form
`peak² > c² × (power + EPS_GATE)`, `EPS_GATE = 1e-9`.

**Parity** (45 field clips, 30 ds36_rain + 15 ds36_gust). In float64, every option (adaptive hold, minimum tracking,
cap ×4 and ×2 with adaptive hold, beta, `fw_zero_filter_state`) matches the rain_anomaly_analysis reference
(`scripts/rain_measurement/cm4_noise_gate/cm4_gated_noise.py` @ `5b6feee`) exactly, frame by frame. In float32 the
masks, estimates and gains still match it exactly; the droop-corrected magnitudes differ by at most 4.5e-7
(relative), from the float32 droop factor. The crest-signal options match the reference at `fd39658` (branch
`vo/cm4-noise-gate-plan`) in all 38 schemes of its `hpf_crest`, `hpf_ratio`, `hpf_ratio_hi` and `hpf_plain` sets,
exactly in float64; in float32 37 meet masks and `N_E` exact and `M_clean_fft` within 1e-5, and in one
(`hpfR2.6`) 2 of 39,240 subframe decisions flip at the threshold (float32 ratio; −0.17 % on that clip). `CM4_LEGACY` is bit-identical to the pre-gate code. One difference from
the reference is deliberate: after a zero entry estimate the reference retries the cap's latch, while the spec (and
this code) leaves the cap off for that event. Full specification and evaluation: the CM4 measurement proposal and
OTA 0x0210 rev 20.

### 2.3 Suppression

Wiener-like gain from the primary-band energy `Eb` and the noise estimate `N_E`:

```
G_pow       = max(Eb − beta·N_E, 0) / (Eb + eps)
G_mag       = clip(sqrt(G_pow), gain_floor, 1.0)
M_clean     = M_band     · G_mag     # suppressed time-domain BPF magnitude
M_clean_fft = M_band_fft · G_mag     # suppressed FFT magnitude sum → noise-cancelled DSD
```

`gain_floor` (0.10) avoids full silence when over-suppressing. Optional outer smoothing of `N_E`
(`smooth_N_E`, off by default and **not implemented in firmware**) uses an asymmetric attack: slow rise
in rain (`ne_attack_alpha_wet` 0.02), faster rise otherwise (`ne_attack_alpha_dry` 0.15), fast fall
(`ne_release_alpha` 0.25).

### 2.4 Two FFT-band metrics

`M_band_fft` / `E_band_fft` use `legacy_band_bins()`, floor-based bin edges that reproduce
`disdrometer_legacy.h`'s integer macros, rather than the round-based `hz_to_bin()` used for the rain and
primary bands. Firmware does the same (`legacy_low_bin` / `legacy_high_bin` in `band_noise_dsd.c`). This
lines the unsuppressed FFT magnitude sum up with the legacy `drop_energy_level` band, so suppression can
be compared side by side.

The bins match but the input doesn't: `M_band_fft` is computed from the 350 Hz high-passed frame (Python
`band_noise_estimator.py`, firmware `band_noise_dsd.c` `run_rain_detector(x_hpf, …)`), while
`drop_energy_level` uses the raw frame. The 4th-order 350 Hz HPF attenuates about 1.3 dB (power) at
400 Hz and less above it, so without correction `M_band_fft` (and therefore `M_clean_fft`) reads slightly
low against the raw path at the bottom of the band.

**Droop correction** (`gate.droop_corr`; off by default and in the legacy preset, on in the first setting)
divides each band bin's magnitude by the HPF's `|H(f)|` before the band sum. It is applied as one factor per frame,
`droop_ratio = Σ |X_k| / |H_k| ÷ Σ |X_k|` over the band bins, to `M_band_fft` and `M_clean_fft`. The
detector, buffer and gain are unchanged. `droop_ratio` is in the frame output and processor state.

**Filter start** (`fw_zero_filter_state`, default False): Python seeds the HPF/BPF states at steady state
scaled by the first sample after each `reset()`; firmware zeroes them (`band_noise_dsd_reset()` clears
`filters_init`, and the CMSIS biquad init zeroes the state). Only the first frames after a reset differ.
Use True for firmware parity vectors (the C-port acceptance set uses it). It is not part of the setting label.

### 2.5 Telemetry and the batch adapter

- `BandNoiseEnergyStats`: rolling `total_energy_sum`, `rain_energy_sum`, `noise_energy_sum` and
  buffer-health counters (`noise_buffer_underflow_frame_count` = frames with no estimate, `frames_since_noise_update`,
  `noise_buffer_min_valid_count`), read and cleared once per report interval with `read_and_reset_energy_stats()`
  (once a minute on the device). The CM4 proposal's debug_info NC-block additions are counted there too: vetoed
  subframes by cause (`veto_crest_` / `veto_hold_` / `veto_mt_subframe_count`; `veto_g0_subframe_count` in G0
  mode), `stale_frame_count`, `warmup_frame_count`, `no_learn_run_max` (longest run of frames with nothing
  learned, within the interval), `gain_floor_frame_count`, `n_pre`, `n_raw_max`, `n_raw_over_trigger_frame_count`
  (N_raw > 4 × N_pre, N_pre > 0 only) and `cap_active_frame_count`. The threshold-dependent ones (frames pushed
  under the threshold and their raw W, mean gain above it) are in the histogram report (section 2.7). Processed /
  expected frames, frame overruns, the Set B generation and the block version are firmware-only.
- `BandNoiseEstimatorProcessor`: wraps the estimator for `audio_processing_framework`. It takes a mono
  array and a params dict (nested `det.*` and `gate.*` overrides allowed; an unknown `gate.*` key raises;
  presets `CM4_FIRST_SETTING` and `CM4_LEGACY` are params dicts; `setm.*` keys set Set M, section 2.7; an unknown
  `setm.*` key raises; `results` and `state` carry `cm4_setting`, `state` also `cm4_set_b` and `cm4_set_m`), frames
  at `hop == frame_len` (required:
  IIR state carries across frames), and returns `(results_dict, state_dict)`. `state_dict` has per-frame
  arrays of the `BandNoiseFrameOut` fields (`M_band`, `E_band`, `N_E`, `subE`, `G_mag`, `M_clean`,
  `M_clean_fft`, …), and `results_dict` has summary medians; the energy stats appear once, as a
  cumulative snapshot under `state["energy_stats"]`.

### 2.6 Configuration (Python default = firmware value today)

Python defaults are pluvira `master`'s values (the legacy preset). Where the first setting (`CM4_FIRST_SETTING`,
the new firmware's compiled default) differs, its value is given in brackets. "Set B" = OTA 0x0210 rev 20 Set B
field (new firmware, not in pluvira `master`).

| Python (`BandNoiseEstimatorConfig` / `.det` / `.gate`) | Firmware (`band_noise_dsd.h`) | Value | Effect |
|---|---|---|---|
| `band_hz` | `BAND_BPF_LO/HI` | 400–700 Hz | Band for energy, noise and suppression |
| `hp_cutoff_hz`, `hp_order`; `bpf_order` | `s_hpf_coeffs`, BPF coefficients in `band_noise_dsd.c` | 350 Hz, 4; 4 | Butterworth HPF (broadband loudness) and 400–700 Hz BPF, precomputed SOS |
| `frame_len`, `subframe_len`, `subhop` | `BAND_NOISE_FRAME_LEN`, `_SUB_LEN`, `_SUBHOP` | 512, 128, 128 | Frame / subframe layout (4 subframes) |
| `W` / `W_min` | `BAND_NOISE_W` / `_W_MIN` | 30 / 10 | Ring buffer length / warm-up |
| `q` | `BAND_NOISE_Q`; Set B `band_noise_q` | 0.30 (first setting 0.45) | Noise quantile |
| `ema_alpha` | `BAND_NOISE_EMA_ALPHA` | 1.0 | Quantile smoothing (1.0 = none) |
| `noise_buffer_ttl_frames` | `BAND_NOISE_BUFFER_TTL_FRAMES` | 200 | Max entry age |
| `beta` | `BAND_NOISE_BETA`; Set B `beta` | 1.0 | Oversubtraction |
| `gain_floor` | `BAND_NOISE_GAIN_FLOOR` | 0.10 | Minimum gain |
| `noise_replenish_from_all_subframes` | `BAND_NOISE_REPLENISH_FROM_ALL` | off | Replenishment fallback |
| `noise_replenish_q` | `BAND_NOISE_REPLENISH_Q` | 0.20 | Replenish quantile |
| `noise_q_replenish_alpha` / `_normal_alpha` | `BAND_NOISE_Q_REPLENISH_ALPHA` / `_NORMAL_ALPHA` | 0.2 / 0.1 | Effective-q adaptation |
| `smooth_N_E` (+ attack/release alphas) | not implemented | off | Outer N_E smoothing |
| `det.M_db` / `det.N_db` | `BAND_RAIN_M_DB` / `_N_DB` | 6 / 3 dB | FFT whole-frame trigger |
| `det.band_rise_db` / `det.excess_rise_db` | `BAND_RAIN_BAND_RISE_DB` / `_EXCESS_RISE_DB` | 6 / 3 dB | Time-domain onset trigger |
| `det.k_subframes` | `BAND_RAIN_HOLD_SUBFRAMES` | 2 | Hold after a trigger |
| `det.min_Ehpf` / `det.min_Eband` | `BAND_RAIN_MIN_EHPF` / `_MIN_EBAND` | 1e-10 / 1e-12 | Floors for dB rises |
| `gate.gate_mode` | Set B `gate_mode` | `"g0"` (first setting `"ncrest"`) | Which mask decides learning |
| `gate.crest_c` | Set B `crest_c` | off (first setting 3.7, on the HPF crest) | ncrest threshold |
| `gate.warmup_crest` | Set B `warmup_crest` | 3.4 | Warm-up and stale-guard crest |
| `gate.stale_k` | Set B `stale_k` | 0 (first setting 0) | Stale-floor guard (0 = off); window 8 subframes, fixed |
| `gate.k_post` | Set B `k_post` | 0 (first setting 3) | Hold after a flagged window |
| `gate.droop_corr` | Set B `droop_corr` | off (first setting on) | HPF droop correction of the band bins |
| `gate.hold_db_per_sub`, `gate.k_max` | Set B, same names | 0, 0 | Adaptive hold (off) |
| `gate.mt_db`, `gate.mt_win`, `gate.mt_rank` | Set B, same names | 0, 8, 1 | Minimum tracking (off) |
| `gate.cap_mult` | Set B `cap_mult` | 0 | Pre-event cap (off) |
| `gate.crest_signal` | no field: firmware ncrest = `"hpf"` | `"bpf"` (first setting `"hpf"`) | Crest on the high-pass output (firmware) or band-pass (Python only) |
| `gate.crest_noise_ref`, `gate.crest_k`, `gate.ratio_alpha` | no field: firmware = `"band"` | `"band"`, 1.0, 1/30 | Noise term in the crest formula; other values Python only |
| `cap_entry_frames` | event entry = end of the 3 s check (`disdrometer.c`) | 65 | Offline stand-in for event entry (0 = `latch_pre_event()` only) |
| `fw_zero_filter_state` | firmware always zeroes | False | Filter state after reset |
| `set_m.t_raw` (`setm.t_raw`) | `RAIN_ENERGY_THRESHOLD`; Set M `t_raw` | 0.6 | Raw histogram count threshold and origin |
| `set_m.e_min`, `set_m.t_max`, `set_m.nc_c` | Set M, same names | 0.6, 0.6, 0 | NC count threshold `t_nc` (section 2.7) |
| `set_m.log_factor` | `RAIN_LOG_FACTOR`; Set M `log_factor` | 0.6 | Bin width, both histograms |
| `set_m.dsd_raw_nc`, `set_m.calibration_id` | Set M, same names | raw, 0 | `dsd_raw` source; cloud calibration ID (a label here) |
| `set_m.r_alpha` | R averaging rate, compile-time, value to come | 0.05 (provisional) | R's running average |

### 2.7 Raw and noise-cancelled histograms (`cm4_dsd.py`, Set M)

`Cm4DsdAccumulator` bins each frame as firmware does (`disdrometer_legacy.c` `accumulate_histogram` /
`accumulate_nc_histogram`), with the OTA rev 20 thresholds:

```
raw:  counts if E > t_raw,      bin = floor(ln(1 + (E − t_raw)·factor) / ln 1.13), 0..31;   W_raw += E
NC:   t_nc = min(E_min + c·R, t_max), or t_max while R is not valid
      counts if M_clean_fft > t_nc, bin from (M_clean_fft − t_nc);                     W_nc += M_clean_fft − (t_nc − E_min)
NC bin weights: E_min + (1.13^k − 1) / factor      (raw: t_raw + …), so the calibration does not move with t_nc
R = running average of M_clean_fft over frames with fft_rain_frame = 0
```

`E` is `drop_energy_level`: the band magnitude sum of the **unfiltered** frame on the legacy bins, as firmware's
raw path (`disdrometer_process_sample()` bins the original buffer) and the legacy emulator compute it, so no HPF and no
droop correction. The NC path uses `M_clean_fft` (HPF path, corrected when droop correction is on). Set M values must
lie on the OTA grids (thresholds and factor in 0.005 steps, `c` in 0.1 steps), as the encoder requires. With the defaults (0.6 / 0.6 / 0.6, c 0)
both are today's histograms. `dsd_raw_nc` selects which one is reported as `dsd_raw`.

R's averaging rate and seeding are compile-time constants still to be set from simulations. Here, provisionally: R
starts empty at reset; a frame updates R only when `fft_rain_frame` is 0 and the estimator has an estimate; the first
such frame seeds R, later ones apply `R += r_alpha·(M_clean_fft − R)`; a frame's `t_nc` uses R from earlier frames.

The processor's state has per-frame `t_nc`, `R`, `r_valid`, `raw_bin`, `nc_bin` (−1 = not counted) and the report
`state["dsd"]`: both histograms, `dsd_raw`, the weighted sums and counts, `pushed_under_frames` and
`pushed_under_raw_w` (raw counts, NC does not), `mean_gain_above_t_raw` (mean gain over frames the raw histogram
counts) and the range of `t_nc`. The processor reports a clip as one interval; streaming code calls
`read_and_reset()` once a minute (R carries on; `reset()` clears it with the estimator).

## 3. Evaluated behaviour

Offline results from rain_anomaly_analysis (DS-36 wind work and the CM4 parameter assessment, HW3.0
recordings), all for today's firmware, i.e. the legacy preset and Python default (G0, q 0.30); results for the
first setting are in the CM4 measurement proposal. They describe the noise estimator's response, not verified
loss or gain of true rain: the recordings carry their own native noise, and there is no clean-rain reference.

- **Firmware defaults vs the old notebook overrides.** The overrides used in early test notebooks
  (rise 8/4 dB, `smooth_N_E`, W 28, EMA 0.25, TTL 28 and others) were never ported to firmware. The two
  that matter, the rise thresholds and `smooth_N_E`, each move results by up to about 3.5–5 percentage
  points, most at −5 dB, and pull in opposite directions; as a set they stay within about 1.3 pp of
  firmware on 10 s clips and about 4 pp in 120 s streams. The recommendation is to keep the firmware
  defaults.
- **Wind response.** At rain-band 0 dB and q = 0.30, the noise estimate rises by a median 0.599 of the
  added wind energy (0.587 in steady state); higher q raises this but also lowers rain output. Across
  levels it falls from about 0.84 at 20 dB to about 0.58 at −5 dB.
- **Tracking.** At 0 dB the estimate reaches 90 % of a wind step in about 0.71 s and releases in about
  0.52 s. The 0.5 s wind ramp alone accounts for about 0.43 s and 0.31 s, so the estimator adds about
  0.3 s and 0.2 s.
- **Possible over-suppression in heavy rain.** Against noise floors taken from the quietest impact-free
  blocks of each clip, CM4's mean noise estimate at q = 0.30 is higher than the 10th-percentile floor in
195/195 clips, the 20th in 193/195 and the 30th in 149/195. In classes 10–12 its
  rain-output reduction (median 12.8 %) is close to the 30th-percentile floor's (12.3 %) but far above
  the 10th-percentile floor's (4.1 %). This is consistent with some rain leaking into the noise
  estimate, but doesn't establish it.
- **Scale against CM7.** CM4's `N_E` ≈ 0.114 × the sum of CM7's noise PSD over the 400–700 Hz bins
  (HW3.0, 250 no-rain clips; 0.122 on white noise).

Sources (rain_anomaly_analysis; files from open PRs appear at these links once merged):
[`learnings/cm4_wind_noise_quantile_findings.md`](https://github.com/Arable/rain_anomaly_analysis/blob/main/learnings/cm4_wind_noise_quantile_findings.md) (PR #6),
[`learnings/cm4_pulse_excluded_noise_findings.md`](https://github.com/Arable/rain_anomaly_analysis/blob/main/learnings/cm4_pulse_excluded_noise_findings.md) (PR #6),
[`notebooks/rain_measurement/cm4_fw_vs_override_params.ipynb`](https://github.com/Arable/rain_anomaly_analysis/blob/main/notebooks/rain_measurement/cm4_fw_vs_override_params.ipynb) (PR #6),
[`presentations/summary_slides/slide_numbers_explained.md`](https://github.com/Arable/rain_anomaly_analysis/blob/main/presentations/summary_slides/slide_numbers_explained.md) (PR #6),
[`learnings/cm4_cm7_noise_scale_handoff.md`](https://github.com/Arable/rain_anomaly_analysis/blob/main/learnings/cm4_cm7_noise_scale_handoff.md) (PR #7).

## 4. Open points

- The estimator is single-band by design (`band_hz`). There is no per-mode-band CM4 noise estimate; a
  per-band version would need `BandNoiseEstimator` itself to be generalised.
- How the three reported rain rates (section 2, Status) are used downstream, and whether cloud
  precipitation uses only the raw DSD, hasn't been checked. Check the reporting path before comparing
  field data against either.
- The band-noise skip while the scratch area is in use (section 2, Status) is from reading the source;
  how often it happens on devices hasn't been measured.
- HW3.5 microphones and gain differ from HW3.0; none of the results above have been repeated on HW3.5.
- The legacy DSD emulator (section 1.2) doesn't model the noise-cancelled histogram. `BandNoiseEstimatorProcessor`
  now bins it per frame (section 2.7), but that hasn't been compared with device data.
- Provisional choices to settle with the firmware port: R's averaging rate (`r_alpha`) and seeding (section 2.7), and
  the frames over which the NC block's "mean gain above the threshold" is taken (here: frames the raw histogram
  counts).
- Whether a full-minute audio recording and the device's `dsd_raw` row for the same minute cover the same audio
  hasn't been checked, so a direct emulator-vs-device comparison on those minutes is not yet validated.
