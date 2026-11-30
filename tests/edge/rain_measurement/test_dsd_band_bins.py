"""Verify the legacy DSD band indices match firmware's integer-DF macros.

Firmware (CM4/Inc/disdrometer_legacy.h) computes DF = SAMPLING_FREQ/FFT_SAMPLE_LENGTH
in integer C arithmetic: 11162/512 = 21, not 21.80. With that DF the rain band
(400-700 Hz) is bins 20..33 inclusive, PFT (100-1500 Hz) is 5..70 inclusive, and
the FFT-DSD windows start at 300/21 = 14 and 1000/21 = 47.

Each frame is a pure cosine at an exact bin centre, so with the rectangular
window there is no leakage and only that one bin carries energy.
"""

import numpy as np
import pytest

from audio_processing_tools.edge.band_noise_estimator import BandNoiseEstimatorConfig
from audio_processing_tools.edge.rain_estimator import estimate_rain_from_audio
from audio_processing_tools.host_analysis.device_dsd_processing_emulator import DsdProcessingEmualtor

FS = 11162
N = 512
LOUDNESS_BINS = 32


def _tone_at_bin(k: int, n_frames: int = 1) -> np.ndarray:
    n = np.arange(N * n_frames)
    return np.cos(2 * np.pi * k * n / N)


def _emulator() -> DsdProcessingEmualtor:
    return DsdProcessingEmualtor(fs=FS, frame_length=N, hop_length=N, bwindow=False)


def test_emulator_indices_match_firmware_macros():
    emu = _emulator()
    assert emu.dF_fw == 21
    assert emu.dF == pytest.approx(FS / N)
    assert (emu.rain_low_idx, emu.rain_high_idx) == (20, 33)
    assert (emu.pft_low_idx, emu.pft_high_idx) == (5, 70)
    assert (emu.lwin_start_idx, emu.lwin_end_idx) == (14, 32)
    assert (emu.hwin_start_idx, emu.hwin_end_idx) == (47, 65)


@pytest.mark.parametrize("k, counted", [(19, False), (20, True), (33, True), (34, False)])
def test_emulator_rain_band_edges(k, counted):
    emu = _emulator()
    emu.process_audio_frame(_tone_at_bin(k))
    assert bool(emu.energy_histogram[:LOUDNESS_BINS].sum() == 1) is counted


def test_emulator_pft_includes_high_index():
    emu = _emulator()
    emu.process_audio_frame(_tone_at_bin(70))
    assert emu.peak_histogram[70] == 1


@pytest.mark.parametrize("k, counted", [(19, False), (20, True), (33, True), (34, False)])
def test_rain_estimator_band_edges(k, counted):
    out = estimate_rain_from_audio(_tone_at_bin(k), fs=FS, frame_length=N)
    assert out["n_frames"] == 1
    assert (out["rain_energy_frame_count"] == 1) is counted


def test_emulator_reports_true_hz():
    text = str(_emulator())
    assert "21.80 Hz" in text
    assert "hwin = 1000 1417 Hz" in text  # bin 65 * 21.80, not 65 * 21


def test_fs_below_frame_length_is_rejected():
    # Integer DF would be 8000 // 8192 = 0, a configuration the firmware never runs: a clear error, not a
    # ZeroDivisionError or a silently different bin spacing.
    fs, n = 8000, 8192
    with pytest.raises(ValueError, match="must be >= n_fft"):
        DsdProcessingEmualtor(fs=fs, frame_length=n, hop_length=n, bwindow=False)
    with pytest.raises(ValueError, match="must be >= n_fft"):
        estimate_rain_from_audio(np.zeros(2 * n), fs=fs, frame_length=n)
    cfg = BandNoiseEstimatorConfig(fs=fs, frame_len=n)
    cfg.det.n_fft = n
    with pytest.raises(ValueError, match="must be >= n_fft"):
        cfg.validate()


# energy_histogram layout: 32 loudness bins, then 30 PFT slots, then the 38 FFT-window
# slots (19 lower-window bins 14..32, 19 upper-window bins 47..65).
FFT_SLOT0 = 32 + 30


@pytest.mark.parametrize(
    "k, slot",
    [(13, None), (14, 0), (32, 18), (33, None), (46, None), (47, 19), (65, 37), (66, None)],
)
def test_fft_energies_window_slots(k, slot):
    """calculate_fft_energies writes window bins 14..32 / 47..65 into energy_histogram[62:100]."""
    emu = _emulator()
    emu.freq_histogram[k] = 1000.0
    emu.calculate_fft_energies()
    fft_part = emu.energy_histogram[FFT_SLOT0:]
    # An empty bin maps to int(log(0 + 2.719) * 25) = 25; the 1000-energy bin to 172.
    baseline = int(np.log(2.719) * 25.0)
    loud = int(np.log(1000.0 + 2.719) * 25.0)
    expected = np.full(38, baseline)
    if slot is not None:
        expected[slot] = loud
    np.testing.assert_array_equal(fft_part, expected)
    assert not emu.energy_histogram[:FFT_SLOT0].any()


@pytest.mark.parametrize("k, counted", [(4, False), (5, True)])
def test_emulator_pft_low_edge(k, counted):
    """PFT starts at bin 5: a tone at bin 4 is not counted."""
    emu = _emulator()
    emu.process_audio_frame(_tone_at_bin(k))
    assert bool(emu.peak_histogram[k] == 1) is counted
    assert emu.peak_histogram[:5].sum() == 0


def test_float_fs_gives_the_same_bins():
    """fs=11162.0 gives the same integer DF and band edges as fs=11162."""
    int_emu = _emulator()
    float_emu = DsdProcessingEmualtor(fs=float(FS), frame_length=N, hop_length=N, bwindow=False)
    for attr in ("dF_fw", "rain_low_idx", "rain_high_idx", "pft_low_idx", "pft_high_idx",
                 "lwin_start_idx", "lwin_end_idx", "hwin_start_idx", "hwin_end_idx"):
        assert getattr(float_emu, attr) == getattr(int_emu, attr), attr
    for k in (19, 20, 33, 34):
        a = estimate_rain_from_audio(_tone_at_bin(k), fs=FS, frame_length=N)
        b = estimate_rain_from_audio(_tone_at_bin(k), fs=float(FS), frame_length=N)
        assert a["rain_energy_frame_count"] == b["rain_energy_frame_count"]


def test_zero_frame_length_is_rejected():
    """frame_len = 0 is a ValueError, not a ZeroDivisionError from the bin-spacing division."""
    cfg = BandNoiseEstimatorConfig(frame_len=0)
    cfg.det.n_fft = 0
    with pytest.raises(ValueError, match="n_fft"):
        cfg.validate()
