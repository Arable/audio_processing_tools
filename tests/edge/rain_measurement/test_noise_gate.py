"""CM4 noise-learning gate (NoiseGateConfig / NcrestLearningGate), HPF droop correction, fw_zero_filter_state,
pre-event cap and the debug_info NC-block counters.

Defaults are today's behaviour (CM4_LEGACY, pluvira master); CM4_FIRST_SETTING (approved 2026-12-17: HPF crest 3.7,
stale guard off; the new firmware's compiled default) turns the new logic on. Gate unit tests run the band-pass crest
(CM4_FIRST_SETTING_BPF, the historical first setting) so they can drive the gate from one signal; the HPF crest has
its own tests.
Frame-by-frame parity with the rain_anomaly_analysis reference (cm4_gated_noise.py @ 5b6feee) and bit-identity of
CM4_LEGACY with the pre-gate code were checked on real clips outside this suite (see the PR).
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.signal as spsig

from audio_processing_tools.edge.band_noise_estimator import (
    CM4_FIRST_SETTING,
    CM4_FIRST_SETTING_BPF,
    CM4_LEGACY,
    STALE_WIN,
    BandNoiseEstimator,
    BandNoiseEstimatorConfig,
    NcrestLearningGate,
    NoiseFrameDetectorConfig,
    NoiseGateConfig,
    cm4_setting_name,
)
from audio_processing_tools.edge.band_noise_processor import BandNoiseEstimatorProcessor

FS = 11162
N = 512
S = 4
SUB = 128
FW = {"sample_rate": FS, "hop": N, "dtype": "float32"}


# gate unit tests: the band-pass crest (historical first setting), so mask() needs only the band-pass signal
FIRST_GATE = {k.split(".", 1)[1]: v for k, v in CM4_FIRST_SETTING_BPF.items() if k.startswith("gate.")}


def _first_cfg(**kw) -> BandNoiseEstimatorConfig:
    """BandNoiseEstimatorConfig at the historical first setting (q 0.45, ncrest on the BPF output, droop on)."""
    return BandNoiseEstimatorConfig(q=CM4_FIRST_SETTING_BPF["q"], gate=NoiseGateConfig(**FIRST_GATE), **kw)


def _gate(dtype=np.float64, **kw) -> NcrestLearningGate:
    return NcrestLearningGate(NoiseGateConfig(**{**FIRST_GATE, **kw}), subframes_per_frame=S, dtype=dtype)


def _noise(n: int, seed: int = 0, scale: float = 0.01) -> np.ndarray:
    return scale * np.random.default_rng(seed).standard_normal(n)


def _clip(seed: int = 0) -> np.ndarray:
    """10 s of noise with a few short 550 Hz bursts (drop-like events)."""
    x = _noise(FS * 10, seed)
    t = np.arange(48)
    for start in (30_000, 60_000, 90_000):
        x[start:start + 48] += 0.4 * np.sin(2 * np.pi * 550 * t / FS) * np.exp(-t / 12)
    return x.astype(np.float32)


# ---------------------------------------------------------------- presets / defaults

def test_defaults_are_todays_behaviour():
    cfg = BandNoiseEstimatorConfig()
    g = cfg.gate
    assert (cfg.q, cfg.beta) == (0.30, 1.0)
    assert (g.mode, g.crest_c, g.k_post, g.warmup_crest, g.stale_k, g.droop_corr) == ("g0", None, 0, 3.4, 0.0, False)
    assert (g.hold_db_per_sub, g.k_max, g.mt_db, g.mt_win, g.mt_rank) == (0.0, 0, 0.0, 8, 1)
    assert cfg.fw_zero_filter_state is False
    est = BandNoiseEstimator(cfg)
    assert est.ncrest_gate is None and est.droop_inv_h is None
    assert cm4_setting_name(cfg) == "legacy"


def test_first_setting_preset_turns_new_logic_on():
    cfg = BandNoiseEstimatorProcessor()._build_config({**FW, **CM4_FIRST_SETTING})
    est = BandNoiseEstimator(cfg)
    assert est.ncrest_gate is not None and est.droop_inv_h is not None and cfg.q == 0.45
    assert cm4_setting_name(cfg) == "first_setting"
    x = _clip()
    _, a = BandNoiseEstimatorProcessor().run(x, {**FW, **CM4_FIRST_SETTING})
    _, b = BandNoiseEstimatorProcessor().run(x, dict(FW))
    assert a["cm4_setting"] == "first_setting" and b["cm4_setting"] == "legacy"
    assert np.all(a["droop_ratio"] > 1.0)
    assert not np.array_equal(a["rain_submask"], b["rain_submask"])


@pytest.mark.parametrize("params,name", [
    ({}, "legacy"),
    (dict(CM4_LEGACY), "legacy"),
    ({"q": 0.31}, "custom"),
    ({"gate.droop_corr": True}, "custom"),
    (dict(CM4_FIRST_SETTING), "first_setting"),
    ({**CM4_FIRST_SETTING, "gate.gate_mode": 1}, "first_setting"),
    ({**CM4_FIRST_SETTING, "gate.mt_win": 4}, "first_setting"),     # minimum tracking off: window has no effect
    ({**CM4_FIRST_SETTING, "gate.k_post": 2}, "custom"),
    ({**CM4_FIRST_SETTING, "beta": 0.9}, "custom"),
    ({"force_learn_all": True}, "custom"),                         # settings outside Set B count too
    ({**CM4_FIRST_SETTING, "W": 20}, "custom"),
    ({**CM4_FIRST_SETTING, "gate.cap_mult": 4}, "custom"),
    ({**CM4_FIRST_SETTING, "cap_entry_frames": 10}, "custom"),
    ({**CM4_FIRST_SETTING, "setm.e_min": 0.4}, "custom"),           # both presets keep Set M at today's values
    ({"setm.dsd_raw_nc": True}, "custom"),
    ({**CM4_FIRST_SETTING, "det.M_db": 8.0}, "custom"),
    ({**CM4_FIRST_SETTING, "fw_zero_filter_state": True}, "first_setting"),   # firmware filter start, not a setting
    ({"noise_buffer_ttl_frames": 100}, "custom"),
    ({"learn_during_rain": True}, "custom"),
    ({**CM4_FIRST_SETTING, "dtype": "float64"}, "first_setting"),  # precision only
])
def test_cm4_setting_label(params, name):
    res, st = BandNoiseEstimatorProcessor().run(_clip(), {**FW, **params})
    assert res["cm4_setting"] == st["cm4_setting"] == name
    assert st["cm4_set_b"]["q"] == st["config"].q
    assert set(st["cm4_set_b"]) == set(CM4_LEGACY)


def test_cm4_setting_label_without_frames():
    res, st = BandNoiseEstimatorProcessor().run(np.zeros(100, dtype=np.float32), {**FW, **CM4_FIRST_SETTING})
    assert res["n_frames"] == 0 and res["cm4_setting"] == st["cm4_setting"] == "first_setting"


GOLDEN = Path(__file__).parent / "data" / "band_noise_legacy_golden.npz"


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_legacy_preset_matches_pre_gate_outputs(dtype):
    """The default and CM4_LEGACY reproduce the pre-gate code exactly. The golden file holds origin/main 7c15068's
    default outputs (G0, q 0.30, no droop) on _clip(0); regenerate only from pre-gate code."""
    golden = np.load(GOLDEN)
    keys = sorted({k.split("/", 1)[1] for k in golden.files})
    assert {"M_band_fft", "M_clean_fft", "N_sub", "rain_submask"} <= set(keys)
    for params in ({}, dict(CM4_LEGACY)):
        _, st = BandNoiseEstimatorProcessor().run(_clip(), {**FW, **params, "dtype": dtype})
        for k in keys:
            np.testing.assert_array_equal(st[k], golden[f"{dtype}/{k}"], err_msg=k)
    assert golden[f"{dtype}/rain_submask"].any() and not golden[f"{dtype}/rain_submask"].all()
    assert np.all(st["droop_ratio"] == 1.0)
    est = BandNoiseEstimator(BandNoiseEstimatorProcessor()._build_config({**FW, **CM4_LEGACY}))
    assert est.ncrest_gate is None and est.droop_inv_h is None and est.cfg.q == 0.30


def test_subclass_attribute_names_do_not_collide():
    """rain_anomaly_analysis cm4_gated_noise.py subclasses BandNoiseEstimator and sets gate / inv_h / n_sub_prev on
    it. Those names must not drive this class's own gate or droop correction: legacy outputs stay the golden ones."""
    class Sub(BandNoiseEstimator):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.gate = object()                          # the reference's own NoiseGateConfig
            self.inv_h = np.full(14, 2.0)                 # the reference's own droop table
            self.n_sub_prev = 0.0

    golden = np.load(GOLDEN)
    est = Sub(BandNoiseEstimatorConfig(dtype=np.float32))
    est.reset()
    x = _clip()
    m = np.array([est.process_frame(x[i * N:(i + 1) * N]).M_band_fft for i in range(x.size // N)])
    np.testing.assert_array_equal(m.astype(np.float32), golden["float32/M_band_fft"])


def test_first_setting_differs_from_legacy():
    golden = np.load(GOLDEN)
    _, st = BandNoiseEstimatorProcessor().run(_clip(), {**FW, **CM4_FIRST_SETTING})
    assert not np.array_equal(st["M_clean_fft"], golden["float32/M_clean_fft"])


def test_presets_set_every_gate_field():
    names = {f"gate.{k}" for k in NoiseGateConfig.__dataclass_fields__}
    for preset in (CM4_LEGACY, CM4_FIRST_SETTING):
        assert names <= set(preset)


# ---------------------------------------------------------------- ncrest gate

def test_warmup_uses_plain_crest():
    """N = 0: a window is flagged when max|x| / rms > warmup_crest, whatever crest_c is."""
    flat = np.ones(N)                                     # crest 1 everywhere
    spike = np.ones(N)
    spike[200] = 20.0                                     # subframe 1; windows (0,1) and (1,2) crest ~ 14
    g = _gate(k_post=0)
    assert not g.mask(flat, 0.0).any() and g.warm
    g = _gate(k_post=0)
    np.testing.assert_array_equal(g.mask(spike, 0.0), [True, True, True, False])
    g = _gate(k_post=0, warmup_crest=30.0)                # above the spike's crest: nothing flagged
    assert not g.mask(spike, 0.0).any()


def _sine(amp: float = 0.01) -> tuple[np.ndarray, float]:
    """A steady 550 Hz tone and the per-subframe noise floor N_sub that matches it (ncrest ~ 1, never flagged)."""
    x = amp * np.sin(2 * np.pi * 550 * np.arange(N) / FS)
    return x, SUB * amp * amp / 2.0


def test_ncrest_is_referenced_to_previous_floor():
    """For zero-mean audio ncrest^2 = peak^2 / (mean x^2 + N^2): the same peak is flagged over a low floor and not
    over a high one."""
    x, _ = _sine(1.0)
    x[300] = 3.0                                          # plain crest ~4.2 in windows (1,2) and (2,3)
    g = _gate(k_post=0, stale_k=0.0)
    np.testing.assert_array_equal(g.mask(x, 1e-6 * SUB), [False, True, True, True])
    assert not g.warm
    g = _gate(k_post=0, stale_k=0.0)
    assert not g.mask(x, 4.0 * SUB).any()                 # N = 2: ncrest = 3 / sqrt(0.5 + 4) ~ 1.4 < 2.4


def test_stale_guard_needs_plain_crest():
    """When every recent subframe is > stale_k x N_sub, a window also needs plain crest > warmup_crest."""
    quiet, _ = _sine(1.0)
    tiny = 1e-6                                           # far below the signal: the floor is out of date
    x = quiet.copy()
    x[300] = 2.2                                          # plain crest ~3.1: above crest_c 2.4, below warmup_crest 3.4

    def second_frame(gate, frame):
        assert not gate.mask(quiet, tiny).any()          # fills the STALE_WIN history (crest 1.41)
        return gate.mask(frame, tiny)

    assert second_frame(_gate(k_post=0, stale_k=0.0), x).any()        # guard off: flagged
    assert not second_frame(_gate(k_post=0, stale_k=4.0), x).any()   # guard on: vetoed by plain crest
    x2 = quiet.copy()
    x2[300] = 6.0                                         # plain crest well above 3.4: flagged again
    assert second_frame(_gate(k_post=0, stale_k=4.0), x2).any()


def test_stale_guard_waits_for_full_history():
    quiet, _ = _sine(1.0)
    x = quiet.copy()
    x[300] = 2.2
    assert STALE_WIN == 8
    # first frame: 4 subframes of history (< STALE_WIN), so the guard is not active yet
    assert _gate(k_post=0, stale_k=4.0).mask(x, 1e-6).any()


def test_k_post_carries_into_next_frame():
    quiet, n_sub = _sine()
    g = _gate(k_post=3, stale_k=0.0)
    assert not g.mask(quiet, n_sub).any()
    first = quiet.copy()
    first[300] += 1.0                                     # subframe 2 -> windows (1,2), (2,3); hold 3 past the end
    np.testing.assert_array_equal(g.mask(first, n_sub), [False, True, True, True])
    assert g.carry == 3
    m = g.mask(quiet, n_sub)                              # quiet next frame: only the carried subframes are marked
    np.testing.assert_array_equal(m, [True, True, True, False])
    assert g.carry == 0
    assert not g.mask(quiet, n_sub).any()


def test_straddling_window_vetoes_only_this_frame():
    """A burst in frame 1's last subframe is seen again by frame 2's window over (frame 1 last, frame 2 first)."""
    quiet, n_sub = _sine()
    g = _gate(k_post=0, stale_k=0.0)
    first = quiet.copy()
    first[-20] += 1.0
    np.testing.assert_array_equal(g.mask(first, n_sub), [False, False, True, True])
    np.testing.assert_array_equal(g.mask(quiet, n_sub), [True, False, False, False])
    g = _gate(k_post=0, stale_k=0.0)
    g.mask(quiet, n_sub)
    x = quiet.copy()
    x[5] += 1.0                                           # burst at the start of frame 2: windows (prev,0) and (0,1)
    np.testing.assert_array_equal(g.mask(x, n_sub), [True, True, False, False])


def test_adaptive_hold_uses_k_post_as_minimum():
    """hold = clip(ceil(L / D), k_post, k_max), L = the window's larger subframe energy above the floor in dB."""
    quiet, n_sub = _sine()
    x = quiet.copy()
    x[10] += 1.0                                          # subframe 0, ~22 dB above the floor

    def run(**kw):
        g = _gate(stale_k=0.0, **kw)
        g.mask(quiet, n_sub)
        return g.mask(x, n_sub), g.carry

    m, carry = run(k_post=1, hold_db_per_sub=5.0, k_max=4)   # ceil(22 / 5) = 5 -> k_max 4
    assert m.all() and carry == 2                         # window (0,1) marks subframes 0..1 + 4 = 0..5
    m, carry = run(k_post=1, hold_db_per_sub=5.0, k_max=2)
    assert m.all() and carry == 0                         # capped at 2: 0..3
    m, carry = run(k_post=1, hold_db_per_sub=100.0, k_max=4) # ceil(0.2) = 1 = k_post
    np.testing.assert_array_equal(m, [True, True, True, False])
    m, carry = run(k_post=3, hold_db_per_sub=100.0, k_max=4) # below the minimum: k_post 3
    assert m.all() and carry == 1


@pytest.mark.parametrize("k_post", [1, 3])
def test_adaptive_hold_warmup_is_fixed_two(k_post):
    """In warm-up the adaptive hold is a fixed 2 subframes whatever k_post is (CM4 proposal, algorithm spec)."""
    spike = np.ones(N)
    spike[10] = 20.0                                      # subframe 0: windows (0,1) flagged, hold 2 -> 0..3
    g = _gate(k_post=k_post, hold_db_per_sub=5.0, k_max=4, stale_k=0.0)
    np.testing.assert_array_equal(g.mask(spike, 0.0), [True, True, True, True])
    assert g.warm and g.carry == 0
    spike2 = np.ones(N)
    spike2[400] = 20.0                                    # subframe 3: window (2,3), hold 2 -> carry 2
    g = _gate(k_post=k_post, hold_db_per_sub=5.0, k_max=4, stale_k=0.0)
    g.mask(spike2, 0.0)
    assert g.carry == 2
    g = _gate(k_post=k_post, stale_k=0.0)                 # fixed hold: warm-up uses k_post
    g.mask(spike2, 0.0)
    assert g.carry == k_post


def test_minimum_tracking_keeps_out_loud_subframes():
    n_sub = 1.0
    g = _gate(k_post=0, stale_k=0.0, crest_c=1e3, mt_db=6.0, mt_win=4, mt_rank=1)
    quiet = _noise(N, 9, 1e-2)
    assert not g.mask(quiet, n_sub).any()
    loud = quiet.copy()
    loud[SUB * 3:] *= 10.0                                # subframe 3: +20 dB over the recent minimum
    np.testing.assert_array_equal(g.mask(loud, n_sub), [False, False, False, True])


def test_reset_clears_gate_state():
    g = _gate(k_post=3, stale_k=0.0)
    x = _noise(N, 10, 1e-2)
    x[-20] += 1.0
    g.mask(x, 1e-4 * SUB)
    assert g.carry and g.prev is not None
    g.reset()
    assert g.carry == 0 and g.prev is None and g.ehist.size == 0


def test_estimator_feeds_previous_frame_floor_and_floor_reset_rewarms():
    est = BandNoiseEstimator(_first_cfg(dtype=np.float32))
    x = _clip()
    for i in range(40):
        est.process_frame(x[i * N:(i + 1) * N])
    assert est.gate_n_sub_prev > 0 and not est.ncrest_gate.warm
    est.reset_noise_estimator()
    assert est.gate_n_sub_prev == 0.0
    est.process_frame(x[40 * N:41 * N])
    assert est.ncrest_gate.warm


# ---------------------------------------------------------------- droop correction

def test_droop_ratio_matches_hpf_response():
    est = BandNoiseEstimator(_first_cfg(dtype=np.float64))
    assert (est.band_b0, est.band_b1) == (20, 33)
    f = np.arange(20, 34) * FS / N
    hpf = spsig.butter(4, 350.0, btype="highpass", fs=FS, output="sos")
    np.testing.assert_allclose(est.droop_inv_h, 1.0 / np.abs(spsig.sosfreqz(hpf, worN=f, fs=FS)[1]))
    assert np.all(est.droop_inv_h >= 1.0)

    x = _clip(1)
    _, on = BandNoiseEstimatorProcessor().run(x, {**FW, **CM4_FIRST_SETTING, "dtype": "float64"})
    _, off = BandNoiseEstimatorProcessor().run(
        x, {**FW, **CM4_FIRST_SETTING, "dtype": "float64", "gate.droop_corr": False})
    r = on["droop_ratio"]
    assert np.all(r > 1.0) and np.all(r <= est.droop_inv_h.max())
    np.testing.assert_allclose(on["M_band_fft"], off["M_band_fft"] * r, rtol=1e-12)
    np.testing.assert_array_equal(on["N_sub"], off["N_sub"])           # detector, buffer and gain are unchanged
    np.testing.assert_array_equal(on["G_mag"], off["G_mag"])
    np.testing.assert_allclose(on["M_clean_fft"], off["M_clean_fft"] * r, rtol=1e-12)


# ---------------------------------------------------------------- filter state

def test_fw_zero_filter_state_after_reset():
    x = _clip(2) + np.float32(0.05)                       # offset, so the seeded and zero starts differ
    est = BandNoiseEstimator(BandNoiseEstimatorConfig(dtype=np.float32, fw_zero_filter_state=True))
    a = est.process_frame(x[:N])
    est.process_frame(x[N:2 * N])
    est.reset()
    assert est._need_zi_seed
    b = est.process_frame(x[:N])
    assert a.E_hpf == b.E_hpf and a.E_band == b.E_band  # zero state again after reset()

    est_seed = BandNoiseEstimator(BandNoiseEstimatorConfig(dtype=np.float32))
    c = est_seed.process_frame(x[:N])
    assert c.E_band != a.E_band

    zero = BandNoiseEstimator(BandNoiseEstimatorConfig(dtype=np.float32, fw_zero_filter_state=True))
    zero.process_frame(np.zeros(N, dtype=np.float32))
    assert zero.hpf_zi is not None and not np.any(zero.hpf_zi) and not np.any(zero.bpf_zi)


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("kw", [
    dict(gate_mode="g1"),
    dict(gate_mode=True),
    dict(gate_mode=2),
    dict(crest_c=None),
    dict(crest_c=1.0),
    dict(warmup_crest=1.0),
    dict(k_post=-1),
    dict(mt_win=5),
    dict(mt_win=10),
    dict(mt_rank=0),
    dict(mt_rank=4),
    dict(mt_db=-1.0),
    dict(k_max=2),                                        # k_max without adaptive hold
    dict(hold_db_per_sub=5.0, k_post=1, k_max=5),         # k_max <= 4
    dict(hold_db_per_sub=5.0, k_post=0, k_max=4),         # minimum hold >= 1
    dict(hold_db_per_sub=5.0, k_post=3, k_max=2),
    dict(gate_mode="g0", crest_c=None, mt_db=6.0),       # options that need the ncrest gate
    dict(k_post=-0.5),                                    # counts must be integers, not truncated
    dict(k_post=2.0),
    dict(k_post=True),
    dict(mt_win=4.9),
    dict(mt_rank=1.9),
    dict(hold_db_per_sub=5.0, k_post=1, k_max=3.5),
    dict(cap_mult=3),                                     # firmware Set B: 0 or 2, 4, ..., 14
    dict(cap_mult=16),
    dict(cap_mult=-2),
    dict(cap_mult=1.0),
    dict(cap_mult=True),
    # mode 0 (G0): ncrest-only fields off, as firmware Set B (proposal "Validation", OTA encoder rev 20)
    dict(gate_mode="g0", crest_c=None, k_post=3, stale_k=0.0),
    dict(gate_mode="g0", crest_c=2.4, k_post=0, stale_k=0.0),
    dict(gate_mode="g0", crest_c=None, k_post=0, stale_k=4.0),
    dict(gate_mode="g0", crest_c=None, k_post=0, stale_k=0.0, cap_mult=4),
    dict(gate_mode="g0", crest_c=None, k_post=0, stale_k=0.0, warmup_crest=3.0),
    dict(gate_mode="g0", crest_c=None, k_post=0, stale_k=0.0, mt_win=4),
])
def test_gate_config_rejects(kw):
    with pytest.raises(ValueError):
        NoiseGateConfig(**{**FIRST_GATE, **kw}).validate()


@pytest.mark.parametrize("mode,name", [(0, "g0"), (1, "ncrest"), ("g0", "g0"), ("ncrest", "ncrest")])
def test_gate_mode_accepts_firmware_codes(mode, name):
    base = FIRST_GATE if name == "ncrest" else {k.split(".", 1)[1]: v for k, v in CM4_LEGACY.items() if "gate." in k}
    g = NoiseGateConfig(**{**base, "gate_mode": mode})
    g.validate()
    assert g.mode == name


def test_ncrest_needs_tiling_subframes():
    with pytest.raises(ValueError, match="tile"):
        _first_cfg(subframe_len=256, subhop=128).validate()
    BandNoiseEstimatorConfig(subframe_len=256, subhop=128).validate()   # legacy (G0) has no such limit


def test_processor_rejects_unknown_gate_key():
    with pytest.raises(ValueError, match="unknown noise-gate parameter"):
        BandNoiseEstimatorProcessor().run(_clip(), {**FW, "gate.crest": 2.4})


@pytest.mark.parametrize("kw", [dict(force_learn_all=True), dict(learn_during_rain=True),
                                dict(noise_replenish_from_all_subframes=True)])
def test_ncrest_mask_is_the_only_learning_veto(kw):
    """CM4 proposal: in ncrest mode the mask is the only learning veto (no forced learning, no replenishment)."""
    with pytest.raises(ValueError, match="only learning veto"):
        _first_cfg(**kw).validate()
    BandNoiseEstimatorConfig(**kw).validate()                           # G0 keeps today's options


@pytest.mark.parametrize("cap", [0, 2, 4.0, 14])
def test_cap_mult_accepts_firmware_values(cap):
    NoiseGateConfig(**{**FIRST_GATE, "cap_mult": cap}).validate()


# ---------------------------------------------------------------- veto causes, precision

def test_veto_causes_partition_the_mask():
    """crest = a flagged window's own subframes, hold = held only, mt = minimum tracking only; disjoint, OR = mask."""
    spike = np.ones(N)
    spike[200] = 20.0                                     # warm-up: windows (0,1) and (1,2) flagged, k_post 3
    g = _gate(k_post=3, stale_k=0.0)
    m = g.mask(spike, 0.0)
    np.testing.assert_array_equal(g.veto_crest, [True, True, True, False])
    np.testing.assert_array_equal(g.veto_hold, [False, False, False, True])
    assert not g.veto_mt.any() and m.all()

    x, n_sub = _sine(0.01)
    x = x.copy()
    x[3 * SUB:] *= 5.0                                    # louder steady tone in subframe 3: no crest, mt vetoes it
    g = _gate(k_post=3, stale_k=0.0, mt_db=3.0)
    m = g.mask(x, n_sub)
    assert not g.veto_crest.any() and not g.veto_hold.any()
    np.testing.assert_array_equal(g.veto_mt, [False, False, False, True])
    np.testing.assert_array_equal(m, g.veto_mt)


def test_gate_runs_in_the_estimator_dtype():
    """float32 estimator: the gate's statistics and comparisons are float32 (firmware); float64 for the reference."""
    for dt in (np.float32, np.float64):
        est = BandNoiseEstimator(_first_cfg(dtype=dt))
        est.process_frame(_clip(0)[:N])
        assert est.ncrest_gate.dtype is dt and est.ncrest_gate.ehist.dtype == dt
        assert est.droop_inv_h.dtype == dt


def test_float32_and_float64_gate_agree_on_clip():
    x = _clip(0)
    _, a = BandNoiseEstimatorProcessor().run(x, {**FW, **CM4_FIRST_SETTING})
    _, b = BandNoiseEstimatorProcessor().run(x, {**FW, **CM4_FIRST_SETTING, "dtype": "float64"})
    np.testing.assert_array_equal(a["rain_submask"], b["rain_submask"])


# ---------------------------------------------------------------- pre-event cap

def _step_audio(n_quiet: int = 40, n_loud: int = 60) -> np.ndarray:
    """Quiet noise, then noise 10x louder (100x energy): a noise rise inside an event."""
    return np.concatenate([_noise(n_quiet * N, 1), _noise(n_loud * N, 2, scale=0.1)])


def _cap_est(cap_mult=4, **kw) -> BandNoiseEstimator:
    """First setting with the cap (ncrest only, as firmware). The loud noise is learned once the stale guard is on."""
    return BandNoiseEstimator(BandNoiseEstimatorConfig(
        q=CM4_FIRST_SETTING["q"], dtype=np.float64, gate=NoiseGateConfig(**{**FIRST_GATE, "cap_mult": cap_mult}),
        **{"cap_entry_frames": 20, **kw}))


def test_cap_limits_estimate_to_multiple_of_entry_estimate():
    est, x = _cap_est(), _step_audio()
    outs = [est.process_frame(x[i * N:(i + 1) * N]) for i in range(x.size // N)]
    n_pre = outs[19].N_sub[0]                             # latched after the 20th frame (end of the entry check)
    assert n_pre > 0 and est.cap_n_pre == pytest.approx(float(n_pre))
    for o in outs[:20]:
        assert not o.cap_active and o.N_sub[0] == o.N_sub_raw
    for o in outs[20:]:
        assert o.N_sub[0] == pytest.approx(min(o.N_sub_raw, 4.0 * n_pre))
        assert o.cap_active == (o.N_sub_raw > 4.0 * n_pre)
    assert outs[-1].cap_active and outs[-1].N_sub_raw > 4.0 * n_pre
    assert est.gate_n_sub_prev == pytest.approx(4.0 * n_pre)   # N_eff is the next frame's floor
    st = est.get_energy_stats()
    assert st.n_pre == pytest.approx(float(n_pre))
    assert st.cap_active_frame_count == sum(o.cap_active for o in outs) > 0
    assert st.n_raw_over_trigger_frame_count == sum(o.N_sub_raw > 4.0 * n_pre for o in outs[20:])
    assert st.n_raw_max == pytest.approx(max(o.N_sub_raw for o in outs))
    est.reset_energy_stats()
    assert est.get_energy_stats().n_pre == pytest.approx(float(n_pre))   # event-scoped, still reported
    est.reset()
    assert est.cap_n_pre is None and est.get_energy_stats().n_pre == 0.0


def test_cap_off_for_event_when_entry_estimate_is_zero():
    """N_pre = 0 at entry (no estimate yet): no cap for the whole event, even once an estimate exists."""
    est, x = _cap_est(cap_entry_frames=1), _step_audio()
    outs = [est.process_frame(x[i * N:(i + 1) * N]) for i in range(x.size // N)]
    assert est.cap_n_pre == 0.0
    assert not any(o.cap_active for o in outs) and all(o.N_sub[0] == o.N_sub_raw for o in outs)


def test_cap_manual_latch_matches_automatic():
    x = _step_audio()
    auto, manual = _cap_est(), _cap_est(cap_entry_frames=0)
    a, m = [], []
    for i in range(x.size // N):
        a.append(auto.process_frame(x[i * N:(i + 1) * N]).N_sub[0])
        m.append(manual.process_frame(x[i * N:(i + 1) * N]).N_sub[0])
        if i == 19:
            manual.latch_pre_event()
            manual.latch_pre_event()                       # once per event
    np.testing.assert_array_equal(a, m)


def test_cap_off_is_unchanged():
    x = _step_audio()
    on, off = _cap_est(cap_mult=0), BandNoiseEstimator(_first_cfg(dtype=np.float64))
    for i in range(x.size // N):
        a, b = on.process_frame(x[i * N:(i + 1) * N]), off.process_frame(x[i * N:(i + 1) * N])
        assert a.N_sub[0] == b.N_sub[0] and not a.cap_active


# ---------------------------------------------------------------- debug_info NC-block counters

def _longest_run(flags: np.ndarray) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def test_nc_block_counters_first_setting():
    _, st = BandNoiseEstimatorProcessor().run(_clip(0), {**FW, **CM4_FIRST_SETTING})
    es, m = st["energy_stats"], st["rain_submask"]
    vc, vh, vm = st["veto_crest"], st["veto_hold"], st["veto_mt"]
    assert not (vc & vh).any() and not (vc & vm).any() and not (vh & vm).any()
    np.testing.assert_array_equal(vc | vh | vm, m)
    assert es["veto_crest_subframe_count"] == vc.sum() > 0
    assert es["veto_hold_subframe_count"] == vh.sum() > 0
    assert es["veto_mt_subframe_count"] == vm.sum() == 0      # minimum tracking off in the first setting
    assert es["veto_g0_subframe_count"] == 0
    assert es["stale_frame_count"] == st["stale"].sum()
    assert es["warmup_frame_count"] == (st["n_sub_prev"] == 0).sum() >= 1
    assert es["gain_floor_frame_count"] == (st["G_mag"] <= 0.1).sum()
    assert es["no_learn_run_max"] == _longest_run(m.all(axis=1))
    assert es["noise_buffer_underflow_frame_count"] == (~st["estimate_valid"]).sum()   # frames with no estimate


def test_nc_block_counters_legacy():
    _, st = BandNoiseEstimatorProcessor().run(_clip(0), FW)
    es, m = st["energy_stats"], st["rain_submask"]
    assert es["veto_g0_subframe_count"] == m.sum() > 0
    assert es["veto_crest_subframe_count"] == es["veto_hold_subframe_count"] == es["stale_frame_count"] == 0
    assert not st["veto_crest"].any()


def test_result_keys_do_not_depend_on_clip_length():
    short, _ = BandNoiseEstimatorProcessor().run(_clip()[:100], FW)
    full, _ = BandNoiseEstimatorProcessor().run(_clip(), FW)
    assert set(short) == set(full)


def test_g0_veto_count_is_what_was_kept_out_of_learning():
    """force_learn_all / learn_during_rain learn every subframe: nothing counts as vetoed."""
    for kw in ({"force_learn_all": True}, {"learn_during_rain": True}):
        _, st = BandNoiseEstimatorProcessor().run(_clip(0), {**FW, **kw})
        assert st["rain_submask"].any() and st["energy_stats"]["veto_g0_subframe_count"] == 0


def test_no_learn_run_counts_replenishment_as_an_update():
    """A frame whose only update is a replenished sample is not a frame with nothing learned."""
    est = BandNoiseEstimator(BandNoiseEstimatorConfig(noise_replenish_from_all_subframes=True,
                                                      noise_replenish_only_when_buffer_not_full=False,
                                                      det=NoiseFrameDetectorConfig(k_subframes=40)))
    x = _clip(0)
    outs = [est.process_frame(x[i * N:(i + 1) * N]) for i in range(60)]
    st = est.get_energy_stats()
    assert st.noise_replenish_count > 0
    assert st.no_learn_run_max == max(o.frames_since_noise_update for o in outs)


def test_g0_accepts_droop_and_legacy_values():
    NoiseGateConfig(gate_mode=0, droop_corr=True).validate()
    NoiseGateConfig(gate_mode="g0", crest_c=0).validate()          # firmware code 0 for crest_c in mode 0


def test_label_is_custom_when_the_estimator_class_is_replaced(monkeypatch):
    """The raa reference wrapper swaps band_noise_processor.BandNoiseEstimator; the config no longer says what ran."""
    from audio_processing_tools.edge import band_noise_processor as bnp

    class Other(BandNoiseEstimator):
        pass

    monkeypatch.setattr(bnp, "BandNoiseEstimator", Other)
    res, st = BandNoiseEstimatorProcessor().run(_clip(), FW)
    assert res["cm4_setting"] == st["cm4_setting"] == "custom"


@pytest.mark.parametrize("extra,name", [
    ({"band_hz": [400.0, 700.0]}, "legacy"),                                       # JSON / YAML list = default tuple
    ({"det.rain_bands_hz": np.array(NoiseFrameDetectorConfig().rain_bands_hz)}, "legacy"),
    ({"det.primary_hz": list(NoiseFrameDetectorConfig().primary_hz)}, "legacy"),
    ({"band_hz": [410.0, 700.0]}, "custom"),
])
def test_label_compares_sequence_settings_by_value(extra, name):
    res, _ = BandNoiseEstimatorProcessor().run(_clip(), {**FW, **extra})
    assert res["cm4_setting"] == name


# ---------------------------------------------------------------- crest signal and noise reference (raa handoff 2026-12-17)

@pytest.mark.parametrize("kw", [
    dict(crest_signal="bp"),
    dict(crest_noise_ref="hpf"),
    dict(crest_noise_ref="fixed", crest_k=3.0),             # fixed / ratio need the high-pass crest signal
    dict(crest_noise_ref="ratio"),
    dict(crest_signal="hpf", crest_noise_ref="fixed", crest_k=0.0),
    dict(crest_signal="hpf", crest_noise_ref="ratio", ratio_alpha=0.0),
    dict(crest_signal="hpf", crest_noise_ref="ratio", ratio_alpha=1.5),
])
def test_crest_options_reject(kw):
    with pytest.raises(ValueError):
        NoiseGateConfig(**{**FIRST_GATE, **kw}).validate()


def test_g0_needs_default_crest_options():
    legacy = {k.split(".", 1)[1]: v for k, v in CM4_LEGACY.items() if "gate." in k}
    with pytest.raises(ValueError, match="crest_signal"):
        NoiseGateConfig(**{**legacy, "crest_signal": "hpf"}).validate()


def test_hpf_crest_signal_uses_the_high_pass_output():
    """The crest terms come from x_hpf: a spike only in the high-pass signal is flagged with 'hpf', not with 'bpf'."""
    x_bp, n_sub = _sine(0.01)
    x_hpf = x_bp.copy()
    x_hpf[200] = 0.5
    assert not _gate(k_post=0).mask(x_bp, n_sub, x_hpf=x_hpf).any()
    m = _gate(k_post=0, crest_signal="hpf").mask(x_bp, n_sub, x_hpf=x_hpf)
    np.testing.assert_array_equal(m, [True, True, True, False])
    with pytest.raises(ValueError, match="high-pass output"):
        _gate(crest_signal="hpf").mask(x_bp, n_sub)


def test_noise_ref_none_ignores_the_floor():
    """'none': the plain crest at crest_c, whatever N_sub is; 'band' depends on it."""
    x = _noise(N, 3)
    for n_sub in (1e-6, 1e-2, 1.0):
        a = _gate(crest_signal="hpf", crest_noise_ref="none", stale_k=0.0).mask(x, n_sub, x_hpf=x)
        b = _gate(crest_signal="hpf", crest_noise_ref="none", stale_k=0.0).mask(x, 1e-6, x_hpf=x)
        np.testing.assert_array_equal(a, b)
    assert _gate(crest_signal="hpf", crest_noise_ref="none").noise_factor() == 0.0


def test_noise_ref_fixed_scales_the_floor():
    x = _noise(4 * N, 4)
    for frame in range(4):
        xf = x[frame * N:(frame + 1) * N]
        a = _gate(crest_signal="hpf", crest_noise_ref="fixed", crest_k=4.0, stale_k=0.0).mask(xf, 1e-3, x_hpf=xf)
        b = _gate(crest_signal="hpf", stale_k=0.0).mask(xf, 4e-3, x_hpf=xf)
        np.testing.assert_array_equal(a, b)


def test_noise_ref_ratio_tracks_learned_subframes():
    """r = EMA(subEhpf) / EMA(subE) over learned subframes; seeded by the first one; 1 before; cleared by reset."""
    g = _gate(crest_signal="hpf", crest_noise_ref="ratio", ratio_alpha=0.5, stale_k=0.0, k_post=0)
    assert g.noise_factor() == 1.0
    x, n_sub = _sine(0.01)                                     # steady tone: nothing flagged, all 4 learned
    subE = (x.reshape(S, SUB) ** 2).sum(axis=1)
    m = g.mask(x, n_sub, x_hpf=x, subEhpf=3.0 * subE)
    assert not m.any()
    rh, rb = 3.0 * subE[0], subE[0]
    for i in range(1, S):
        rh, rb = 0.5 * rh + 0.5 * 3.0 * subE[i], 0.5 * rb + 0.5 * subE[i]
    assert g.r_h == pytest.approx(rh) and g.r_b == pytest.approx(rb)
    assert g.noise_factor() == pytest.approx(3.0)
    with pytest.raises(ValueError, match="high-pass subframe energies"):
        g.mask(x, n_sub, x_hpf=x)
    g.reset()
    assert g.noise_factor() == 1.0 and not g.r_seeded


def test_noise_ref_ratio_seeds_once_even_on_silence():
    """Only the first learned subframe seeds the EMAs (handoff); a silent seed keeps r = 1, later energy is averaged."""
    g = _gate(crest_signal="hpf", crest_noise_ref="ratio", ratio_alpha=0.5, stale_k=0.0, k_post=0)
    z = np.zeros(N)
    g.mask(z, 0.0, x_hpf=z, subEhpf=np.zeros(S))
    assert g.r_seeded and g.noise_factor() == 1.0
    x, n_sub = _sine(0.01)
    subE = (x.reshape(S, SUB) ** 2).sum(axis=1)
    g.mask(x, n_sub, x_hpf=x, subEhpf=3.0 * subE)
    rh = rb = 0.0
    for i in range(S):
        rh, rb = 0.5 * rh + 0.5 * 3.0 * subE[i], 0.5 * rb + 0.5 * subE[i]
    assert g.r_h == pytest.approx(rh) and g.r_b == pytest.approx(rb)


def test_hpf_crest_needs_the_high_pass_filter():
    with pytest.raises(ValueError, match="hp_cutoff_hz"):
        BandNoiseEstimatorConfig(hp_cutoff_hz=0.0, gate=NoiseGateConfig(**{**FIRST_GATE, "crest_signal": "hpf"})).validate()


def test_hpf_crest_in_the_estimator():
    x = _clip(0)
    bres, bpf = BandNoiseEstimatorProcessor().run(x, {**FW, **CM4_FIRST_SETTING, "gate.crest_signal": "bpf"})
    res, hpf = BandNoiseEstimatorProcessor().run(x, {**FW, **CM4_FIRST_SETTING})
    assert not np.array_equal(bpf["rain_submask"], hpf["rain_submask"])
    assert res["cm4_setting"] == "first_setting" and bres["cm4_setting"] == "custom"
    for ref in ("none", "fixed", "ratio"):                    # every reference runs through the processor
        BandNoiseEstimatorProcessor().run(x, {**FW, **CM4_FIRST_SETTING, "gate.crest_signal": "hpf",
                                              "gate.crest_noise_ref": ref})


@pytest.mark.parametrize("extra,name", [
    ({"gate.crest_k": 5.0}, "first_setting"),                  # no effect unless crest_noise_ref is 'fixed'
    ({"gate.ratio_alpha": 0.5}, "first_setting"),              # no effect unless 'ratio'
    ({"gate.crest_signal": "bpf"}, "custom"),                  # firmware ncrest is the HPF crest
    ({"gate.crest_noise_ref": "none"}, "custom"),
    ({"gate.stale_k": 4.0}, "custom"),
])
def test_label_with_crest_options(extra, name):
    res, _ = BandNoiseEstimatorProcessor().run(_clip(), {**FW, **CM4_FIRST_SETTING, **extra})
    assert res["cm4_setting"] == name


def test_historical_first_setting_label_and_values():
    """CM4_FIRST_SETTING_BPF is the pre-2026-12-17 first setting (BPF crest 2.4, stale 4); the approved one differs
    only in the crest signal, crest_c and stale_k."""
    assert cm4_setting_name(BandNoiseEstimatorProcessor()._build_config({**FW, **CM4_FIRST_SETTING_BPF})) == \
        "first_setting_bpf"
    diff = {k for k in CM4_FIRST_SETTING if CM4_FIRST_SETTING[k] != CM4_FIRST_SETTING_BPF[k]}
    assert diff == {"gate.crest_signal", "gate.crest_c", "gate.stale_k"}
    assert (CM4_FIRST_SETTING["gate.crest_signal"], CM4_FIRST_SETTING["gate.crest_noise_ref"],
            CM4_FIRST_SETTING["gate.crest_c"], CM4_FIRST_SETTING["gate.stale_k"]) == ("hpf", "band", 3.7, 0.0)


FIRST_GOLDEN = Path(__file__).parent / "data" / "band_noise_first_setting_golden.npz"


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("tag,preset,name", [
    ("first", CM4_FIRST_SETTING, "first_setting"),
    ("first_bpf", CM4_FIRST_SETTING_BPF, "first_setting_bpf"),
])
def test_first_setting_matches_reference_golden(dtype, tag, preset, name):
    """CM4_FIRST_SETTING (HPF crest 3.7, stale 0) and the historical BPF fixture on _clip(0), against the frozen
    vectors in FIRST_GOLDEN (C-port acceptance data):
    - float64: equal to the rain_anomaly_analysis reference (cm4_gated_noise.py @ 6be3651, hpf_check schemes
      'q0.45 k3 hpf3.7 noguard' / 'q0.45 k3', run on apt origin/main) exactly;
    - float32: equal to apt's frozen firmware-precision outputs exactly, and to the reference's float32 run exactly in
      mask, N_sub, N_E and gain; magnitudes within 1e-6 (the reference's droop factor is float64)."""
    golden = np.load(FIRST_GOLDEN)
    res, st = BandNoiseEstimatorProcessor().run(_clip(), {**FW, **preset, "dtype": dtype})
    assert res["cm4_setting"] == name
    keys = sorted({k.split("/", 2)[2] for k in golden.files if k.startswith(f"{tag}/{dtype}/")})
    assert {"M_band_fft", "M_clean_fft", "N_E", "rain_submask"} <= set(keys)
    for k in keys:
        np.testing.assert_array_equal(st[k], golden[f"{tag}/{dtype}/{k}"], err_msg=k)
    m = golden[f"{tag}/{dtype}/rain_submask"]
    assert m.any() and not m.all()
    if dtype == "float32":
        for k in keys:
            r = golden[f"{tag}/ref_float32/{k}"]
            if k in ("M_band_fft", "M_clean_fft"):
                np.testing.assert_allclose(st[k], r, rtol=1e-6, err_msg=k)
            else:
                np.testing.assert_array_equal(st[k], r, err_msg=k)


FW_START_GOLDEN = Path(__file__).parent / "data" / "band_noise_fw_start_golden.npz"


@pytest.mark.parametrize("tag,preset,name", [
    ("first", CM4_FIRST_SETTING, "first_setting"),
    ("legacy", CM4_LEGACY, "legacy"),
])
def test_c_port_acceptance_vectors_firmware_filter_start(tag, preset, name):
    """C-port acceptance set: float32 with the firmware filter start (fw_zero_filter_state True). Frozen apt outputs
    exactly; the raa reference (cm4_gated_noise.py @ 6be3651, same option) in float64 exactly and in float32 for
    mask, N_sub, N_E and gain (magnitudes within 1e-6: the reference's droop factor is float64)."""
    golden = np.load(FW_START_GOLDEN)
    params = {**FW, **preset, "fw_zero_filter_state": True}
    res, st = BandNoiseEstimatorProcessor().run(_clip(), params)
    assert res["cm4_setting"] == name
    keys = sorted({k.split("/", 2)[2] for k in golden.files if k.startswith(f"{tag}/float32/")})
    assert {"M_band_fft", "M_clean_fft", "N_E", "N_sub", "rain_submask"} <= set(keys)
    for k in keys:
        np.testing.assert_array_equal(st[k], golden[f"{tag}/float32/{k}"], err_msg=k)
        r = golden[f"{tag}/ref_float32/{k}"]
        if k in ("M_band_fft", "M_clean_fft"):
            np.testing.assert_allclose(st[k], r, rtol=1e-6, err_msg=k)
        else:
            np.testing.assert_array_equal(st[k], r, err_msg=k)
    _, s64 = BandNoiseEstimatorProcessor().run(_clip(), {**params, "dtype": "float64"})
    for k in keys:
        np.testing.assert_array_equal(s64[k], golden[f"{tag}/ref_float64/{k}"], err_msg=k)
    # the firmware start differs from the Python start (seeded filters) in the first frames only
    _, seeded = BandNoiseEstimatorProcessor().run(_clip(), {**FW, **preset})
    d = np.flatnonzero(np.asarray(seeded["M_band_fft"]) != golden[f"{tag}/float32/M_band_fft"])
    assert d.size and d.max() < 4
