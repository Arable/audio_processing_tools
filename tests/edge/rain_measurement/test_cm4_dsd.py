"""CM4 raw / NC DSD binning with the OTA Set M count thresholds (cm4_dsd.py; OTA 0x0210 rev 20, NC count threshold)."""

import numpy as np
import pytest

from audio_processing_tools.edge.band_noise_estimator import CM4_FIRST_SETTING
from audio_processing_tools.edge.band_noise_processor import BandNoiseEstimatorProcessor
from audio_processing_tools.edge.cm4_dsd import Cm4DsdAccumulator, Cm4SetMConfig, dsd_bin, dsd_bin_weights
from audio_processing_tools.edge.rain_estimator import DSD_WEIGHTS, binning_func

FS, N = 11162, 512
FW = {"sample_rate": FS, "hop": N, "dtype": "float32"}


def _clip(seed: int = 0) -> np.ndarray:
    x = 0.01 * np.random.default_rng(seed).standard_normal(FS * 10)
    t = np.arange(48)
    for start in (30_000, 60_000, 90_000):
        x[start:start + 48] += 0.4 * np.sin(2 * np.pi * 550 * t / FS) * np.exp(-t / 12)
    return x.astype(np.float32)


def _acc(dtype=np.float64, **kw) -> Cm4DsdAccumulator:
    return Cm4DsdAccumulator(Cm4SetMConfig(**kw), dtype=dtype)


def _frame(acc, M, *, E_raw=None, rain=False, valid=True, G=1.0):
    return acc.process_frame(E_raw=M if E_raw is None else E_raw, M_clean_fft=M, fft_rain_frame=rain,
                             estimate_valid=valid, G_mag=G)


# ---------------------------------------------------------------- today's binning

def test_weights_and_bins_match_firmware_formula():
    np.testing.assert_allclose(dsd_bin_weights(0.6, 0.6), DSD_WEIGHTS)
    for E in (0.61, 1.0, 3.7, 25.0, 1e4):
        assert dsd_bin(E, 0.6, 0.6, np.float64) == min(int(binning_func(E)), 31)
    assert dsd_bin(1e9, 0.6, 0.6) == 31


def test_defaults_bin_both_histograms_as_today():
    """Defaults (t_raw = E_min = t_max = 0.6, c = 0): raw bins drop_energy_level, NC bins M_clean_fft, both at
    0.6, weighted sums add the full magnitude, dsd_raw = the raw histogram."""
    _, st = BandNoiseEstimatorProcessor().run(_clip(), {**FW, "dtype": "float64"})
    E, M = st["drop_energy_level"], st["M_clean_fft"]
    np.testing.assert_array_equal(st["t_nc"], 0.6)
    raw_on, nc_on = E > 0.6, M > 0.6
    assert raw_on.sum() > 0 and nc_on.sum() > 0 and nc_on.sum() < raw_on.sum()
    np.testing.assert_array_equal(st["raw_bin"][raw_on], np.minimum(binning_func(E[raw_on]), 31))
    np.testing.assert_array_equal(st["nc_bin"][nc_on], np.minimum(binning_func(M[nc_on]), 31))
    assert (st["raw_bin"][~raw_on] == -1).all() and (st["nc_bin"][~nc_on] == -1).all()
    d = st["dsd"]
    assert d["raw_weighted_sum"] == pytest.approx(E[raw_on].sum())
    assert d["nc_weighted_sum"] == pytest.approx(M[nc_on].sum())
    np.testing.assert_array_equal(d["dsd_raw"], d["raw_hist"])
    assert d["dsd_raw_source"] == "raw" and d["raw_count"] == raw_on.sum() and d["nc_count"] == nc_on.sum()
    assert d["pushed_under_frames"] == (raw_on & ~nc_on).sum()
    assert d["pushed_under_raw_w"] == pytest.approx(E[raw_on & ~nc_on].sum())
    assert d["mean_gain_above_t_raw"] == pytest.approx(st["G_mag"][raw_on].mean())


def test_raw_histogram_input_is_the_unfiltered_frame():
    """Raw histogram = firmware drop_energy_level: |FFT| of the original frame (no HPF, no droop), legacy bins."""
    x = _clip()
    _, st = BandNoiseEstimatorProcessor().run(x, {**FW, **CM4_FIRST_SETTING, "dtype": "float64"})
    want = [np.abs(np.fft.rfft(x[i * N:(i + 1) * N].astype(np.float64)))[20:34].sum() for i in range(len(x) // N)]
    np.testing.assert_allclose(st["drop_energy_level"], want, rtol=1e-12)
    assert not np.allclose(st["drop_energy_level"], st["M_band_fft"] / st["droop_ratio"])   # not the HPF path


def test_dsd_raw_source_switch():
    _, st = BandNoiseEstimatorProcessor().run(_clip(), {**FW, "setm.dsd_raw_nc": True, "setm.calibration_id": 3})
    d = st["dsd"]
    np.testing.assert_array_equal(d["dsd_raw"], d["nc_hist"])
    assert d["dsd_raw_source"] == "nc" and d["calibration_id"] == 3
    assert st["cm4_set_m"]["setm.dsd_raw_nc"] is True and st["cm4_setting"] == "custom"


# ---------------------------------------------------------------- t_nc

def test_t_nc_is_t_max_until_r_is_valid():
    acc = _acc(e_min=0.3, t_max=0.6, nc_c=2.0)
    assert _frame(acc, 1.0, valid=False)["t_nc"] == 0.6      # no estimate yet: R not updated
    assert acc.R is None
    assert _frame(acc, 0.05, rain=True)["t_nc"] == 0.6       # FFT rain frame: R not updated
    assert acc.R is None
    d = _frame(acc, 0.05)                                     # seeds R; its own threshold still t_max
    assert d["t_nc"] == 0.6 and not d["r_valid"] and acc.R == 0.05
    d = _frame(acc, 0.05)
    assert d["r_valid"] and d["t_nc"] == pytest.approx(0.3 + 2.0 * 0.05)
    assert _frame(acc, 0.05, valid=False)["t_nc"] == 0.6      # estimate lost (e.g. reset_noise_estimator)


def test_t_nc_clamped_and_r_running_average():
    acc = _acc(e_min=0.3, t_max=0.6, nc_c=2.0, r_alpha=0.5)
    _frame(acc, 0.1)
    _frame(acc, 0.3)
    assert acc.R == pytest.approx(0.1 + 0.5 * (0.3 - 0.1))
    _frame(acc, 0.5)                                          # R -> 0.35
    assert _frame(acc, 0.5)["t_nc"] == 0.6                    # 0.3 + 2 x 0.35 > t_max


def test_nc_counting_binning_and_weighted_sum_use_t_nc():
    acc = _acc(e_min=0.3, t_max=0.6, nc_c=1.0, r_alpha=1.0)
    _frame(acc, 0.1)                                          # R = 0.1 -> t_nc 0.4 next
    acc.read_and_reset()
    d = _frame(acc, 0.38, E_raw=0.7, G=0.5)                   # under t_nc: not counted; raw counts
    assert d["t_nc"] == pytest.approx(0.4) and d["nc_bin"] == -1 and d["raw_bin"] == 0
    acc.R = 0.1
    d = _frame(acc, 2.0, E_raw=2.5, rain=True, G=0.9)         # rain frame: R unchanged
    assert d["t_nc"] == pytest.approx(0.4)
    assert d["nc_bin"] == dsd_bin(2.0, 0.4, 0.6, np.float64)
    r = acc.report()
    assert r["nc_count"] == 1 and r["nc_weighted_sum"] == pytest.approx(2.0 - (0.4 - 0.3))
    assert r["raw_count"] == 2 and r["raw_weighted_sum"] == pytest.approx(0.7 + 2.5)
    assert r["pushed_under_frames"] == 1 and r["pushed_under_raw_w"] == pytest.approx(0.7)
    assert r["mean_gain_above_t_raw"] == pytest.approx(0.7)
    np.testing.assert_allclose(acc.weights_nc, dsd_bin_weights(0.3, 0.6))   # NC weights: E_min origin


def test_report_boundary_keeps_r_reset_clears_it():
    acc = _acc()
    _frame(acc, 1.0)
    r = acc.read_and_reset()
    assert r["frames"] == 1 and acc.frames == 0 and acc.raw_hist.sum() == 0 and acc.R == 1.0
    acc.reset()
    assert acc.R is None


def test_float32_binning():
    acc = _acc(dtype=np.float32)
    d = _frame(acc, 3.7)
    assert d["nc_bin"] == dsd_bin(3.7, 0.6, 0.6, np.float32)


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("kw", [
    dict(t_raw=0.0), dict(t_raw=3.0),
    dict(e_min=0.7),                                          # e_min > t_max
    dict(e_min=0.0),
    dict(t_max=3.0, e_min=0.6),
    dict(log_factor=0.0), dict(log_factor=1.5),
    dict(nc_c=-0.1), dict(nc_c=7.0),
    dict(calibration_id=256), dict(calibration_id=1.5), dict(calibration_id=True),
    dict(dsd_raw_nc=1),
    dict(r_alpha=0.0), dict(r_alpha=1.5),
    dict(t_raw=0.601), dict(e_min=0.4, t_max=0.553), dict(log_factor=0.612), dict(nc_c=0.15),   # off the OTA grid
])
def test_set_m_rejects(kw):
    with pytest.raises(ValueError):
        Cm4SetMConfig(**kw).validate()


def test_processor_rejects_unknown_set_m_key():
    with pytest.raises(ValueError, match="unknown Set M parameter"):
        BandNoiseEstimatorProcessor().run(_clip(), {**FW, "setm.t_nc": 0.4})
