# audio_processing_tools/edge/cm4_dsd.py
"""
CM4 per-frame DSD binning: the raw and the noise-cancelled (NC) loudness histograms, with the OTA Set M count
thresholds (OTA rain parameter command 0x0210, rev 20, "NC count threshold").

Firmware (pluvira master 57c032c, CM4/Src/disdrometer_legacy.c): per 512-sample frame, the raw path bins the frame's
400-700 Hz FFT magnitude sum E (drop_energy_level) and the NC path bins M_clean_fft, each when above 0.6:

    bin = floor( ln(1 + (E - t) * factor) / ln(1.13) ),  clamped to 0..31;  weighted sum += E

Rev 20 keeps the raw histogram on the constant t_raw and gives the NC histogram its own threshold

    t_nc = min(E_min + c * R, t_max),   R = running average of M_clean_fft over frames with fft_rain_frame = 0

    - until R is valid (after a reset, before the estimator has learned W_MIN noise subframes): t_nc = t_max;
    - an NC frame counts if M_clean_fft > t_nc and is binned with (M_clean_fft - t_nc);
    - NC bin weights use E_min as origin: weight k = E_min + (1.13^k - 1) / factor;
    - the NC weighted sum adds M_clean_fft - (t_nc - E_min).

With the defaults (t_raw = E_min = t_max = 0.6, c = 0, factor 0.6) both histograms are today's.

R's averaging rate and seeding are compile-time constants still to be chosen from simulations (rev 20). Here they are
Cm4SetMConfig.r_alpha (exponential average weight of a new frame) and the seeding rule below; both are provisional:
    R starts empty at reset; a frame updates R only if fft_rain_frame = 0 and the estimator has an estimate (its
    buffer holds W_MIN entries); the first such frame seeds R; later ones do R += r_alpha * (M_clean_fft - R).
    A frame's t_nc uses R from earlier frames; the frame then updates R.

Arithmetic is in the estimator's dtype (float32 = firmware).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

# Compile-time constants of the binning (rain_models.c / disdrometer_legacy.h)
RAIN_LOG_BASE = 1.13
LOUDNESS_N_BINS = 32
# Entry check before an event (disdrometer.c): 3 s of frames. int(3.0 * 11162) // 512 = 65.
ENTRY_CHECK_S = 3.0


@dataclass
class Cm4SetMConfig:
    """
    OTA Set M fields that act on CM4 binning (rev 20), plus the compile-time constants of R.

    t_raw         raw histogram count threshold and bin origin (RAIN_ENERGY_THRESHOLD), 0.6.
    e_min         NC threshold floor and NC bin origin, 0.6.
    t_max         NC threshold ceiling, 0.6 ("never stricter than today").
    nc_c          margin on R; 0 = constant t_nc = e_min (once R is valid).
    log_factor    RAIN_LOG_FACTOR, both histograms, 0.6.
    dsd_raw_nc    dsd_raw source: False = raw histogram (today), True = NC histogram.
    calibration_id  cloud calibration ID sent with the minute (0 = today's W->mm curve). A label here.
    r_alpha       R's averaging weight per frame. Compile-time in firmware; PROVISIONAL value, to be set from
                  simulations (rev 20).
    """
    t_raw: float = 0.6
    e_min: float = 0.6
    t_max: float = 0.6
    nc_c: float = 0.0
    log_factor: float = 0.6
    dsd_raw_nc: bool = False
    calibration_id: int = 0
    r_alpha: float = 0.05

    def validate(self) -> None:
        # Same rules and ranges as the Set M encoder (rain_anomaly_analysis scripts/ota/ota_rain_cmd.py, rev 20):
        # thresholds 0.005 steps up to 2.555, factor up to 1.275, c 0.1 steps up to 6.3, calibration ID 8 bits.
        if not 0.0 < float(self.t_raw) <= 2.555:
            raise ValueError(f"t_raw must be in (0, 2.555], got {self.t_raw}")
        if not 0.0 < float(self.e_min) <= float(self.t_max) <= 2.555:
            raise ValueError(f"need 0 < e_min <= t_max <= 2.555, got e_min {self.e_min}, t_max {self.t_max}")
        if not 0.0 < float(self.log_factor) <= 1.275:
            raise ValueError(f"log_factor must be in (0, 1.275], got {self.log_factor}")
        if not 0.0 <= float(self.nc_c) <= 6.3:
            raise ValueError(f"nc_c must be in [0, 6.3], got {self.nc_c}")
        cid = self.calibration_id
        if isinstance(cid, bool) or not isinstance(cid, (int, np.integer)) or not 0 <= int(cid) <= 255:
            raise ValueError(f"calibration_id must be an integer 0..255, got {cid!r}")
        if not isinstance(self.dsd_raw_nc, (bool, np.bool_)):
            raise ValueError(f"dsd_raw_nc must be a bool, got {self.dsd_raw_nc!r}")
        for name, step in (("t_raw", 0.005), ("e_min", 0.005), ("t_max", 0.005), ("log_factor", 0.005),
                           ("nc_c", 0.1)):
            v = float(getattr(self, name)) / step                 # the encoder rejects values off its grid
            if abs(v - round(v)) > 1e-6:
                raise ValueError(f"{name} must be a multiple of {step} (OTA Set M grid), got {getattr(self, name)}")
        if not 0.0 < float(self.r_alpha) <= 1.0:
            raise ValueError(f"r_alpha must be in (0, 1], got {self.r_alpha}")


def dsd_bin_weights(origin: float, factor: float, *, n_bins: int = LOUDNESS_N_BINS,
                    base: float = RAIN_LOG_BASE) -> np.ndarray:
    """Bin weights (lower bin edges): origin + (base^k - 1) / factor, k = 0..n_bins-1 (rain_models.c:48)."""
    k = np.arange(n_bins, dtype=np.float64)
    return float(origin) + (base ** k - 1.0) / float(factor)


def dsd_bin(E: float, t: float, factor: float, dtype: type = np.float32) -> int:
    """Histogram bin of a counted frame (E > t): floor(ln(1 + (E - t) * factor) / ln(1.13)), clamped to 0..31."""
    dt = dtype
    v = np.floor(np.log(dt(1.0) + (dt(E) - dt(t)) * dt(factor)) / np.log(dt(RAIN_LOG_BASE)))
    return int(min(max(int(v), 0), LOUDNESS_N_BINS - 1))


class Cm4DsdAccumulator:
    """
    Per-frame raw and NC binning with the Set M thresholds; one report (minute) per read_and_reset().

    process_frame() takes the estimator's per-frame outputs: the raw band magnitude sum of the unfiltered frame
    (BandNoiseFrameOut.drop_energy_level), M_clean_fft, fft_rain_frame, whether the estimator had an estimate (its buffer
    holds W_MIN entries) and the frame's gain. The report holds both histograms, their weighted sums, dsd_raw (the
    histogram selected by dsd_raw_nc) and the NC-block counters of the CM4 proposal that depend on the thresholds.
    """

    def __init__(self, cfg: Cm4SetMConfig, *, dtype: type = np.float32):
        cfg.validate()
        self.cfg = cfg
        self.dtype = dtype
        self.weights_raw = dsd_bin_weights(cfg.t_raw, cfg.log_factor)
        self.weights_nc = dsd_bin_weights(cfg.e_min, cfg.log_factor)
        self.reset()

    def reset(self) -> None:
        """Full reset (with the estimator's): R is empty again; the open report is cleared."""
        self.R: Optional[float] = None
        self._clear_report()

    def _clear_report(self) -> None:
        self.raw_hist = np.zeros(LOUDNESS_N_BINS, dtype=np.int64)
        self.nc_hist = np.zeros(LOUDNESS_N_BINS, dtype=np.int64)
        self.raw_w = 0.0
        self.nc_w = 0.0
        self.frames = 0
        self.pushed_under_frames = 0      # raw counts, NC does not
        self.pushed_under_raw_w = 0.0     # their raw E
        self.above_raw_frames = 0         # raw counts (E > t_raw)
        self.above_raw_gain_sum = 0.0     # gain in those frames
        self.t_nc_max = 0.0
        self.t_nc_min = float("inf")
        self.r_invalid_frames = 0

    def t_nc(self, estimate_valid: bool) -> float:
        """This frame's NC threshold from R of earlier frames."""
        c = self.cfg
        if self.R is None or not estimate_valid:
            return float(c.t_max)
        dt = self.dtype
        return float(min(dt(c.e_min) + dt(c.nc_c) * dt(self.R), dt(c.t_max)))

    def process_frame(self, *, E_raw: float, M_clean_fft: float, fft_rain_frame: bool, estimate_valid: bool,
                      G_mag: float) -> Dict[str, Any]:
        c, dt = self.cfg, self.dtype
        r_valid = self.R is not None and estimate_valid
        t_nc = self.t_nc(estimate_valid)
        raw_bin = -1
        if dt(E_raw) > dt(c.t_raw):
            raw_bin = dsd_bin(E_raw, c.t_raw, c.log_factor, dt)
            self.raw_hist[raw_bin] += 1
            self.raw_w += float(E_raw)
            self.above_raw_frames += 1
            self.above_raw_gain_sum += float(G_mag)
        nc_bin = -1
        if dt(M_clean_fft) > dt(t_nc):
            nc_bin = dsd_bin(M_clean_fft, t_nc, c.log_factor, dt)
            self.nc_hist[nc_bin] += 1
            self.nc_w += float(dt(M_clean_fft) - (dt(t_nc) - dt(c.e_min)))
        if raw_bin >= 0 and nc_bin < 0:
            self.pushed_under_frames += 1
            self.pushed_under_raw_w += float(E_raw)
        if not r_valid:
            self.r_invalid_frames += 1
        self.t_nc_max = max(self.t_nc_max, t_nc)
        self.t_nc_min = min(self.t_nc_min, t_nc)
        self.frames += 1
        # R update after this frame's threshold (provisional seeding / rate, see module docstring)
        if estimate_valid and not fft_rain_frame:
            m = float(M_clean_fft)
            self.R = m if self.R is None else float(dt(self.R) + dt(c.r_alpha) * (dt(m) - dt(self.R)))
        return {"t_nc": t_nc, "R": (np.nan if self.R is None else float(self.R)), "r_valid": r_valid,
                "raw_bin": raw_bin, "nc_bin": nc_bin}

    def report(self) -> Dict[str, Any]:
        """The open report (minute) without clearing it."""
        c = self.cfg
        dsd_raw = self.nc_hist if c.dsd_raw_nc else self.raw_hist
        return {
            "raw_hist": self.raw_hist.copy(),
            "nc_hist": self.nc_hist.copy(),
            "dsd_raw": dsd_raw.copy(),
            "dsd_raw_source": "nc" if c.dsd_raw_nc else "raw",
            "calibration_id": int(c.calibration_id),
            "raw_weighted_sum": float(self.raw_w),
            "nc_weighted_sum": float(self.nc_w),
            "raw_count": int(self.raw_hist.sum()),
            "nc_count": int(self.nc_hist.sum()),
            "frames": int(self.frames),
            "pushed_under_frames": int(self.pushed_under_frames),
            "pushed_under_raw_w": float(self.pushed_under_raw_w),
            "mean_gain_above_t_raw": (float(self.above_raw_gain_sum / self.above_raw_frames)
                                      if self.above_raw_frames else float("nan")),
            "t_nc_min": float(self.t_nc_min) if self.frames else float("nan"),
            "t_nc_max": float(self.t_nc_max) if self.frames else float("nan"),
            "r_invalid_frames": int(self.r_invalid_frames),
            "R_last": float("nan") if self.R is None else float(self.R),
        }

    def read_and_reset(self) -> Dict[str, Any]:
        """Close the report (minute boundary): return it and start a new one. R carries on (no estimator reset)."""
        out = self.report()
        self._clear_report()
        return out
