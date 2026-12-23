from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, Optional, Tuple

import numpy as np
import scipy.signal as spsig

from .cm4_dsd import Cm4SetMConfig

EPS = 1e-12

# -----------------------------------------------------------------------------
# Scaling Note:
#   E_band and N_E are both computed as time-domain bandpass energies (sum of squares)
#   over the configured primary band (`band_hz`). This makes them directly comparable
#   for suppression.
#
#   M_band is an amplitude-like metric derived from the same primary-band energy:
#       M_band = sqrt(E_band)
#
#   M_clean is the noise-suppressed primary-band amplitude-like output:
#       M_clean = M_band * G_mag
#
#   FFT power is used by NoiseFrameDetector for the rain/noise-frame decision.
#   M_clean_fft is the suppressed FFT magnitude sum:
#       M_clean_fft = M_band_fft * G_mag
#
#   Since G_mag is a single non-negative scalar per frame, this is exactly
#   equivalent to applying G_mag uniformly to every FFT bin in the band and
#   then summing the resulting magnitudes.
#
#   FFT-domain magnitude and power metrics are not directly comparable to
#   time-domain energies without the appropriate FFT/window normalization.
# -----------------------------------------------------------------------------


# ----------------------------
# helpers
# ----------------------------
def hz_to_bin(f_hz: float, fs: float, n_fft: int) -> int:
    return int(np.clip(np.round(f_hz * n_fft / fs), 0, n_fft // 2))


def firmware_df(fs: float, n_fft: int) -> int:
    """
    disdrometer_legacy.h's DF = SAMPLING_FREQ / FFT_SAMPLE_LENGTH, in integer
    C arithmetic (11162 // 512 = 21, not 21.80). Band-index math only; use
    fs / n_fft for Hz. fs must be at least n_fft: below that the integer DF is
    0, a configuration the firmware never runs, so it is rejected.
    """
    if int(n_fft) < 1:
        raise ValueError(f"n_fft ({n_fft}) must be >= 1")
    df = int(fs) // int(n_fft)
    if df < 1:
        raise ValueError(
            f"fs ({fs}) must be >= n_fft ({n_fft}): the firmware's integer bin spacing "
            "fs // n_fft would be 0 (firmware runs fs = 11162, n_fft = 512)"
        )
    return df


def legacy_band_bins(lo_hz: float, hi_hz: float, fs: float, n_fft: int) -> Tuple[int, int]:
    """
    Band edges matching disdrometer_legacy.h's FFT_LOW_INDEX/FFT_HIGH_INDEX
    macros exactly (integer-division DF, not hz_to_bin's round-to-nearest):
        DF = fs // n_fft            (see firmware_df)
        low_bin  = (lo_hz // DF) + 1
        high_bin = hi_hz // DF
    Used for M_band_fft/E_band_fft's band_hz edges (so the unsuppressed
    FFT-domain reference is comparable to the legacy drop_energy_level path)
    and for the rain band in rain_estimator.estimate_rain_from_audio. Not used
    for the rain-band/primary-band bins in NoiseFrameDetector, which have no
    legacy counterpart to match.
    """
    df = firmware_df(fs, n_fft)
    low_bin = int(lo_hz) // df + 1
    high_bin = int(hi_hz) // df
    return low_bin, high_bin


def db_to_ratio(db: float) -> float:
    # power ratio
    return 10.0 ** (db / 10.0)


def _frame_view(sig: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    sig = np.asarray(sig).reshape(-1)
    if sig.size < frame_len:
        return np.empty((0, frame_len), dtype=sig.dtype)
    T = 1 + (sig.size - frame_len) // hop
    stride = sig.strides[0]
    return np.lib.stride_tricks.as_strided(
        sig,
        shape=(T, frame_len),
        strides=(hop * stride, stride),
        writeable=False,
    )
    
@dataclass
class NoiseFrameDetectorConfig:
    fs: int = 11162
    n_fft: int = 512

    # FFT rain decision:
    # (1) total rain bands sum jump by M dB, AND (2) primary jump by N dB
    M_db: float = 6.0
    N_db: float = 3.0

    # Primary band (Hz)
    primary_hz: Tuple[float, float] = (450.0, 650.0)

    # Rain-mode band list (Hz) used for "total sum"
    rain_bands_hz: Tuple[Tuple[float, float], ...] = (
        (450.0, 650.0),
        (800.0, 1050.0),
        (1500.0, 1800.0),
        (2350.0, 2550.0),
        (3150.0, 3350.0),
    )

    # Hold length (subframes)
    k_subframes: int = 2

    # Time-domain onset triggers (subframe-level)
    #
    # Preferred (scale-independent): dB-rise in band with a guard against overall loudness rises.
    # Compute:
    #   Lb[n] = 10*log10(Eb[n] + eps)
    #   Lh[n] = 10*log10(Ehpf[n] + eps)
    #   dLb = Lb[n] - Lb[n-1]
    #   dLh = Lh[n] - Lh[n-1]
    # Trigger if:
    #   dLb >= band_rise_db  AND  (dLb - dLh) >= excess_rise_db
    band_rise_db: float = 6.0       # ΔLb threshold (typical 4–10 dB)
    excess_rise_db: float = 3.0     # ΔLb - ΔLh threshold (typical 1–6 dB)

    # Ignore onset decisions when energies are extremely small (avoids unstable dB deltas in silence)
    min_Ehpf: float = 1e-10
    min_Eband: float = 1e-12

    # Backward-compatible (scale-dependent) trigger: metric = max(Eb - Eb_prev, 0)/Ehpf >= thr
    # Keep for experimentation; OFF by default.
    use_dE_over_Ehpf: bool = False
    dE_over_Ehpf_thr: float = 0.08  # tune if enabled

    # Optional legacy trigger: Eb jump threshold (dB ratio on linear energy)
    use_D_trigger: bool = False
    D_db: float = 6.0


class NoiseFrameDetector:
    """
    Produces per-subframe rain mask using:
      - FFT-domain: total rain-band sum jump >= M dB AND primary jump >= N dB => whole frame rain
      - Time-domain (preferred): dB-rise in band with guard vs overall loudness rise:
            dLb >= band_rise_db AND (dLb - dLh) >= excess_rise_db
        where Lb = 10*log10(Eb), Lh = 10*log10(Ehpf)
      - Optional (disabled by default): metric = max(Eb - Eb_prev, 0)/Ehpf >= dE_over_Ehpf_thr
      - Optional legacy fallback: Eb > Eb_prev * D_ratio

    Hold logic (k_subframes) is unchanged.
    """
    def __init__(self, cfg: NoiseFrameDetectorConfig, *, subframes_per_frame: int):
        self.cfg = cfg
        self.S = int(subframes_per_frame)

        # FFT bins
        self._rain_bins = []
        for f0, f1 in cfg.rain_bands_hz:
            self._rain_bins.append(
                (hz_to_bin(f0, cfg.fs, cfg.n_fft), hz_to_bin(f1, cfg.fs, cfg.n_fft))
            )
        self._p0 = hz_to_bin(cfg.primary_hz[0], cfg.fs, cfg.n_fft)
        self._p1 = hz_to_bin(cfg.primary_hz[1], cfg.fs, cfg.n_fft)

        self._M_ratio = db_to_ratio(cfg.M_db)
        self._N_ratio = db_to_ratio(cfg.N_db)
        self._D_ratio = db_to_ratio(cfg.D_db)

        # prev FFT energies
        self._prev_rain_sum: Optional[float] = None
        self._prev_primary: Optional[float] = None

        # time-domain state across subframes
        self._prev_Eb: Optional[float] = None
        self._hold = 0

        # dB-rise state (preferred trigger)
        self._prev_Lb: Optional[float] = None
        self._prev_Lh: Optional[float] = None

    @staticmethod
    def _band_sum_power(P: np.ndarray, b0: int, b1: int) -> float:
        b0 = max(0, min(b0, len(P) - 1))
        b1 = max(0, min(b1, len(P) - 1))
        if b1 < b0:
            return 0.0
        return float(np.sum(P[b0:b1 + 1]))

    def fft_rain_from_power(self, P: np.ndarray) -> bool:
        """
        FFT-domain rain decision from an rFFT power spectrum.

        This is used to decide whether the current frame should be treated as rain
        and excluded from noise learning. It is not just a diagnostic path.
        """
        P = np.asarray(P).reshape(-1)

        rain_sum = 0.0
        for (b0, b1) in self._rain_bins:
            rain_sum += self._band_sum_power(P, b0, b1)

        primary = self._band_sum_power(P, self._p0, self._p1)

        if self._prev_rain_sum is None:
            self._prev_rain_sum = rain_sum
            self._prev_primary = primary
            return False

        cond1 = rain_sum > (self._prev_rain_sum + EPS) * self._M_ratio
        cond2 = primary > (self._prev_primary + EPS) * self._N_ratio

        self._prev_rain_sum = rain_sum
        self._prev_primary = primary
        return bool(cond1 and cond2)

    def fft_rain(self, x: np.ndarray) -> bool:
        X = np.fft.rfft(x, n=self.cfg.n_fft)
        P = (X.real * X.real + X.imag * X.imag)
        return self.fft_rain_from_power(P)

    def time_rain_mask_from_subE(
        self,
        subE: np.ndarray,
        subEhpf: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        subE: (S,) configured primary-band BPF energies per subframe
        subEhpf: (S,) HPF energies per subframe (proxy for overall loudness / total S+N)

        Time trigger preference:
          1) dB-rise in band with excess vs overall (scale-independent)
          2) optional Δ(Eb)/Ehpf metric (scale-dependent, off by default)
          3) optional legacy Eb jump in dB ratio (use_D_trigger)
        """
        subE = np.asarray(subE, dtype=np.float64).reshape(-1)
        if subE.size != self.S:
            raise ValueError(f"subE must have shape ({self.S},), got {subE.shape}")

        if subEhpf is not None:
            subEhpf = np.asarray(subEhpf, dtype=np.float64).reshape(-1)
            if subEhpf.size != self.S:
                raise ValueError(f"subEhpf must have shape ({self.S},), got {subEhpf.shape}")

        mask = np.zeros(self.S, dtype=bool)

        band_rise_db = float(self.cfg.band_rise_db)
        excess_rise_db = float(self.cfg.excess_rise_db)
        min_Ehpf = float(self.cfg.min_Ehpf)
        min_Eband = float(self.cfg.min_Eband)

        use_dE_over_Ehpf = bool(self.cfg.use_dE_over_Ehpf)
        dE_over_Ehpf_thr = float(self.cfg.dE_over_Ehpf_thr)

        for s in range(self.S):
            Eb = float(max(subE[s], EPS))

            # hold logic unchanged
            if self._hold > 0:
                mask[s] = True
                self._hold -= 1

            triggered = False

            # (A) Preferred: dB-rise in band, with guard vs overall loudness rise
            if (subEhpf is not None) and (subEhpf.size == self.S):
                Eh = float(subEhpf[s])

                # Only attempt dB-rise logic when energies are above a small floor.
                if (Eh >= min_Ehpf) and (Eb >= min_Eband):
                    Lb = 10.0 * float(np.log10(Eb + EPS))
                    Lh = 10.0 * float(np.log10(Eh + EPS))

                    if (self._prev_Lb is not None) and (self._prev_Lh is not None):
                        dLb = Lb - self._prev_Lb
                        dLh = Lh - self._prev_Lh
                        # Excess band rise above overall rise
                        if (dLb >= band_rise_db) and ((dLb - dLh) >= excess_rise_db):
                            triggered = True

                    self._prev_Lb = Lb
                    self._prev_Lh = Lh
                else:
                    # In near-silence, reset dB history to avoid spurious large deltas.
                    self._prev_Lb = None
                    self._prev_Lh = None

            # (B) Optional: scale-dependent metric = max(Eb - Eb_prev, 0) / Ehpf
            # Kept for backwards compatibility and experiments.
            if (not triggered) and use_dE_over_Ehpf and (subEhpf is not None) and (self._prev_Eb is not None):
                Eh = float(max(subEhpf[s], EPS))
                dE = max(Eb - self._prev_Eb, 0.0)
                metric = dE / (Eh + EPS)
                if metric >= dE_over_Ehpf_thr:
                    triggered = True

            # (C) Optional legacy trigger: Eb jump threshold in dB ratio on linear energy
            if (not triggered) and bool(self.cfg.use_D_trigger) and (self._prev_Eb is not None):
                if Eb > (self._prev_Eb + EPS) * self._D_ratio:
                    triggered = True

            if triggered:
                mask[s] = True
                self._hold = max(self._hold, max(0, int(self.cfg.k_subframes) - 1))

            self._prev_Eb = Eb

        return mask

    def process_frame(
        self,
        x: np.ndarray,
        subE: np.ndarray,
        *,
        subEhpf: Optional[np.ndarray] = None,
        fft_power: Optional[np.ndarray] = None,
    ) -> tuple[bool, np.ndarray]:
        """
        Returns:
          fft_rain_frame, rain_submask(S)
        """
        if fft_power is not None:
            fft_rain_frame = self.fft_rain_from_power(fft_power)
        else:
            fft_rain_frame = self.fft_rain(x)

        time_mask = self.time_rain_mask_from_subE(subE, subEhpf=subEhpf)

        if fft_rain_frame:
            return True, np.ones(self.S, dtype=bool)

        return False, time_mask

    def reset(self) -> None:
        # prev FFT energies
        self._prev_rain_sum = None
        self._prev_primary = None

        # time-domain state
        self._prev_Eb = None
        self._hold = 0
        self._prev_Lb = None
        self._prev_Lh = None


# ----------------------------
# CM4 noise-learning gate (opt-in)
# ----------------------------
# Minimum-subframe-energy window of the stale-floor guard, in subframes (fixed in firmware).
STALE_WIN = 8
# Hold after a flagged window during warm-up when the adaptive hold is on (CM4 proposal: "a fixed 2 subframes,
# whatever k_post is, as in the evaluated reference"). With the fixed hold, warm-up uses k_post.
ADAPTIVE_WARMUP_HOLD = 2
# Pre-event cap multipliers the firmware's Set B can carry (3-bit code x 2; 0 = off).
CAP_MULT_VALUES = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)
# Telemetry: frames whose uncapped estimate exceeds this multiple of N_pre (CM4 proposal, debug_info triggers).
N_RAW_TRIGGER_MULT = 4.0

_GATE_MODES = {0: "g0", 1: "ncrest", "g0": "g0", "ncrest": "ncrest"}


@dataclass
class NoiseGateConfig:
    """
    CM4 noise-learning options. Field names follow the firmware's OTA Set B (schema 2, CM4 measurement proposal
    rev 9); `q` and `beta` (also Set B fields) are on BandNoiseEstimatorConfig. The defaults are the legacy
    preset, today's firmware (pluvira master), so existing callers are unchanged. The new logic runs only when
    asked for: pass CM4_FIRST_SETTING (the compiled default of the new firmware) or set gate fields. Every
    BandNoiseEstimatorProcessor result names the setting that ran (`cm4_setting`, see cm4_setting_name()).

    gate_mode      "g0" (or 0): NoiseFrameDetector's mask decides which subframes are learned (today).
                   "ncrest" (or 1): the noise-referenced crest gate below decides; NoiseFrameDetector still runs
                   for fft_rain_frame telemetry but no longer vetoes learning.
    crest_c        ncrest threshold. Per 256-sample window of the crest signal (crest_signal: the high-pass output in
                   firmware and the first setting, crest_c 3.7; the band-pass output by default) (2 subframes, hop 128, the window
                   that straddles the previous frame included), with N = sqrt(N_sub / subframe_len) from the
                   PREVIOUS frame's estimate:
                       ncrest^2 = max|x|^2 / (mean x^2 - 2 N mean x + N^2),  flagged if > crest_c^2.
    warmup_crest   while N = 0 (warm-up) a window is flagged if its plain crest max|x| / rms(x) > warmup_crest.
                   The stale-floor guard uses the same value (firmware has one field for both).
    stale_k        stale-floor guard: when min(subframe energy over the last STALE_WIN subframes) > stale_k x N_sub,
                   a window is flagged only if its plain crest also exceeds warmup_crest. <= 0 turns it off.
    k_post         subframes kept out after a flagged window (besides the window's own 2), carried into the next
                   frame. Under adaptive hold it is the minimum hold (k_min), as in firmware.
    hold_db_per_sub, k_max
                   adaptive hold (0 = fixed k_post): hold = clip(ceil(L / hold_db_per_sub), k_post, k_max), L = the
                   window's larger subframe energy above the floor, in dB. Needs 1 <= k_post <= k_max <= 4.
                   In warm-up (no floor yet) the hold is ADAPTIVE_WARMUP_HOLD (2) whatever k_post is.
    mt_db, mt_win, mt_rank
                   minimum tracking (mt_db = 0 = off): a subframe is learned only if its energy is
                   <= 10^(mt_db/10) x the mt_rank-th smallest of the last mt_win subframe energies (itself included).
    droop_corr     divide each output-band FFT magnitude (legacy bins, 20..33 at firmware settings) by |H_hpf(f)|
                   before the band sum, so M_band_fft and M_clean_fft include it. Applies in either gate mode;
                   detector, buffer and gain are unchanged.
    crest_signal   signal the crest terms (per-subframe peak, sum, sum of squares, combined over the window) come from:
                   "hpf" = the 350 Hz high-pass output, the signal CM7's TD crest uses: firmware's ncrest mode (decided
                   2026-12-17; not an OTA field). "bpf" = the 400-700 Hz band-pass output: Python only (history, raa
                   parity, CM4_FIRST_SETTING_BPF), not in firmware; the field default. The ncrest test, the warm-up crest
                   and the stale guard's crest use it; the stale-floor energy test, adaptive-hold distance, minimum
                   tracking, cap and buffer stay on the band-pass subframe energies.
    crest_noise_ref
                   noise energy N^2 in the crest formula (N = sqrt(N_sub x factor / subframe_len)): "band" = N_sub as
                   is (today); "none" = no noise term (plain crest at crest_c); "fixed" = N_sub x crest_k; "ratio" =
                   N_sub x r, r = EMA_h / EMA_b of the learned subframes' high-pass / band-pass energies (weight
                   ratio_alpha; the first learned subframe seeds both; updated after each frame's mask, used from the
                   next frame; r = 1 while EMA_b = 0; cleared by a full reset). "fixed" and "ratio" need crest_signal
                   "hpf". Firmware implements "band" only; the others are Python-only research options.
    cap_mult       pre-event cap (0 = off; firmware 2, 4, ..., 14): N_eff = min(N_raw, cap_mult x N_pre), where N_pre
                   is the estimate at the end of the event-entry check (BandNoiseEstimator.latch_pre_event(), or
                   automatically after BandNoiseEstimatorConfig.cap_entry_frames frames). N_eff feeds the gain and is
                   the next frame's floor; the buffer is unchanged. N_pre = 0 at entry means no cap for the whole
                   event. Latched once per event, cleared by a full reset. ncrest mode only (firmware Set B).

    In g0 mode every ncrest-only field must be at its off value (crest_c None, k_post 0, stale_k 0, warmup_crest 3.4,
    no adaptive hold, minimum tracking or cap), as firmware Set B requires; droop_corr is allowed in either mode.

    Decisions are made once per frame from the previous frame's estimate and this frame's samples: the window that
    straddles the previous frame can veto this frame's subframes only (the previous frame's last subframe was
    already learned), and the stale guard uses the whole frame. Supports non-overlapping subframes that tile the
    frame (firmware 512 / 128 / 128). Arithmetic is in the estimator's dtype: float32 as firmware; float64 reproduces
    the rain_anomaly_analysis reference (scripts/rain_measurement/cm4_noise_gate/cm4_gated_noise.py @ 5b6feee) this
    was ported from. Comparisons are strict, in the spec's form peak^2 > c^2 x (power + EPS_GATE), EPS_GATE = 1e-9.
    In ncrest mode the gate's mask is the only learning veto: forced learning, learning during rain and
    replenishment are refused (BandNoiseEstimatorConfig.validate()).
    """
    gate_mode: str = "g0"
    crest_c: Optional[float] = None
    warmup_crest: float = 3.4
    stale_k: float = 0.0
    k_post: int = 0
    droop_corr: bool = False
    hold_db_per_sub: float = 0.0
    k_max: int = 0
    mt_db: float = 0.0
    mt_win: int = 8
    mt_rank: int = 1
    cap_mult: float = 0.0
    crest_signal: str = "bpf"
    crest_noise_ref: str = "band"
    crest_k: float = 1.0
    ratio_alpha: float = 1.0 / 30.0

    @property
    def mode(self) -> str:
        return _GATE_MODES[self.gate_mode]

    def validate(self) -> None:
        if self.gate_mode not in _GATE_MODES or isinstance(self.gate_mode, bool):
            raise ValueError(f"gate_mode must be 'g0' / 0 or 'ncrest' / 1, got {self.gate_mode!r}")
        for name in ("k_post", "k_max", "mt_win", "mt_rank"):   # counts: no silent truncation
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                raise ValueError(f"{name} must be an integer, got {v!r}")
        if int(self.k_post) < 0:
            raise ValueError("k_post must be >= 0")
        if self.hold_db_per_sub < 0:
            raise ValueError("hold_db_per_sub must be >= 0")
        if self.hold_db_per_sub > 0:
            if not (1 <= int(self.k_post) <= int(self.k_max) <= 4):
                raise ValueError("adaptive hold needs 1 <= k_post (minimum hold) <= k_max <= 4")
        elif int(self.k_max) != 0:
            raise ValueError("k_max applies to the adaptive hold only; set hold_db_per_sub > 0 or k_max = 0")
        if int(self.mt_win) not in (4, 6, 8):
            raise ValueError(f"mt_win must be 4, 6 or 8 (firmware Set B), got {self.mt_win}")
        if not (1 <= int(self.mt_rank) <= 3):
            raise ValueError(f"mt_rank must be 1..3, got {self.mt_rank}")
        if self.mt_db < 0:
            raise ValueError("mt_db must be >= 0")
        if self.crest_signal not in ("bpf", "hpf"):
            raise ValueError(f"crest_signal must be 'bpf' or 'hpf', got {self.crest_signal!r}")
        if self.crest_noise_ref not in ("none", "band", "fixed", "ratio"):
            raise ValueError(f"crest_noise_ref must be 'none', 'band', 'fixed' or 'ratio', got {self.crest_noise_ref!r}")
        if self.crest_noise_ref in ("fixed", "ratio") and self.crest_signal != "hpf":
            raise ValueError("crest_noise_ref 'fixed' / 'ratio' scale N to the high-pass band: needs crest_signal 'hpf'")
        if not float(self.crest_k) > 0.0 or not 0.0 < float(self.ratio_alpha) <= 1.0:
            raise ValueError("crest_k must be > 0 and ratio_alpha in (0, 1]")
        cm = self.cap_mult
        if isinstance(cm, bool) or not isinstance(cm, (int, float, np.integer, np.floating)) or not (
            float(cm) == 0.0 or (float(cm) in CAP_MULT_VALUES)
        ):
            raise ValueError(f"cap_mult must be 0 (off) or one of 2, 4, ..., 14 (firmware Set B), got {cm!r}")
        if self.mode == "ncrest":
            if self.crest_c is None or not float(self.crest_c) > 1.0:
                raise ValueError("gate_mode 'ncrest' needs crest_c > 1")
            if not float(self.warmup_crest) > 1.0:
                raise ValueError("gate_mode 'ncrest' needs warmup_crest > 1")
        else:
            # Mode 0 (G0) as firmware Set B carries it (CM4 proposal "Validation"; OTA encoder rev 20): every
            # ncrest-only option off. droop_corr is allowed in either mode.
            if self.crest_c not in (None, 0, 0.0) or int(self.k_post) or float(self.stale_k):
                raise ValueError("gate_mode 'g0': crest_c, k_post and stale_k must be off (None / 0)")
            if self.hold_db_per_sub > 0 or self.mt_db > 0 or float(self.cap_mult) or int(self.k_max):
                raise ValueError("adaptive hold, minimum tracking and the pre-event cap need gate_mode 'ncrest'")
            if self.crest_signal != "bpf" or self.crest_noise_ref != "band":
                raise ValueError("gate_mode 'g0': crest_signal must be 'bpf' and crest_noise_ref 'band'")
            if int(self.mt_win) != 8 or int(self.mt_rank) != 1 or float(self.warmup_crest) != 3.4:
                raise ValueError("gate_mode 'g0': warmup_crest must be 3.4, mt_win 8 and mt_rank 1 (firmware defaults)")


# Firmware Set B presets as BandNoiseEstimatorProcessor params (OTA rev 20, schema 2; rain_anomaly_analysis
# scripts/ota/ota_rain_cmd.py LEGACY_B / TRIAL_B). Each sets every Set B field, so it gives the same configuration
# whatever the defaults are.
# Legacy preset: today's behaviour (pluvira master) and this module's default: G0 gate, q 0.30, beta 1.0,
# droop off, every new option off.
CM4_LEGACY = MappingProxyType({
    "q": 0.30,
    "beta": 1.0,
    "gate.gate_mode": "g0",
    "gate.crest_c": None,
    "gate.k_post": 0,
    "gate.warmup_crest": 3.4,
    "gate.stale_k": 0.0,
    "gate.droop_corr": False,
    "gate.hold_db_per_sub": 0.0,
    "gate.k_max": 0,
    "gate.mt_db": 0.0,
    "gate.mt_win": 8,
    "gate.mt_rank": 1,
    "gate.cap_mult": 0.0,
    "gate.crest_signal": "bpf",
    "gate.crest_noise_ref": "band",
    "gate.crest_k": 1.0,
    "gate.ratio_alpha": 1.0 / 30.0,
})
# First setting (approved 2026-12-17): the compiled default of the new firmware and the OTA rev 20 Set B default.
# Crest on the 350 Hz HPF output with the uncorrected band N, crest_c 3.7, stale guard off. Opt-in here.
CM4_FIRST_SETTING = MappingProxyType({
    "q": 0.45,
    "beta": 1.0,
    "gate.gate_mode": "ncrest",
    "gate.crest_c": 3.7,
    "gate.k_post": 3,
    "gate.warmup_crest": 3.4,
    "gate.stale_k": 0.0,
    "gate.droop_corr": True,
    "gate.hold_db_per_sub": 0.0,
    "gate.k_max": 0,
    "gate.mt_db": 0.0,
    "gate.mt_win": 8,
    "gate.mt_rank": 1,
    "gate.cap_mult": 0.0,
    "gate.crest_signal": "hpf",
    "gate.crest_noise_ref": "band",
    "gate.crest_k": 1.0,
    "gate.ratio_alpha": 1.0 / 30.0,
})
# Historical regression fixture: the first setting before 2026-12-17 (TRIAL_B, proposal rev 9): crest on the BPF
# output at 2.4, stale guard 4. Not in firmware (the BPF crest is Python only). Label "first_setting_bpf".
CM4_FIRST_SETTING_BPF = MappingProxyType({
    "q": 0.45,
    "beta": 1.0,
    "gate.gate_mode": "ncrest",
    "gate.crest_c": 2.4,
    "gate.k_post": 3,
    "gate.warmup_crest": 3.4,
    "gate.stale_k": 4.0,
    "gate.droop_corr": True,
    "gate.hold_db_per_sub": 0.0,
    "gate.k_max": 0,
    "gate.mt_db": 0.0,
    "gate.mt_win": 8,
    "gate.mt_rank": 1,
    "gate.cap_mult": 0.0,
    "gate.crest_signal": "bpf",
    "gate.crest_noise_ref": "band",
    "gate.crest_k": 1.0,
    "gate.ratio_alpha": 1.0 / 30.0,
})


def cm4_set_b(cfg: "BandNoiseEstimatorConfig") -> dict:
    """The Set B values of a config, keyed as the presets are (q, beta, gate.*)."""
    out = {"q": float(cfg.q), "beta": float(cfg.beta)}
    for k in NoiseGateConfig.__dataclass_fields__:
        out[f"gate.{k}"] = getattr(cfg.gate, k)
    return out


def cm4_set_m(cfg: "BandNoiseEstimatorConfig") -> dict:
    """The Set M binning values of a config (setm.*), plus the provisional compile-time r_alpha."""
    return {f"setm.{f.name}": getattr(cfg.set_m, f.name) for f in fields(cfg.set_m)}


def _same_value(a: Any, b: Any) -> bool:
    """Equal by value: sequences and arrays element-wise (a JSON list equals the default tuple), dataclasses by field."""
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        return type(a) is type(b) and all(_same_value(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        try:
            x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        except (TypeError, ValueError):
            return False
        return x.shape == y.shape and bool(np.array_equal(x, y))
    return bool(a == b)


def _non_set_b_at_defaults(cfg: "BandNoiseEstimatorConfig") -> bool:
    """True when every field outside Set B (q, beta, gate) equals BandNoiseEstimatorConfig()'s, dtype and
    fw_zero_filter_state (how firmware starts its filters) excepted."""
    ref = BandNoiseEstimatorConfig()
    for f in fields(cfg):
        if f.name in ("q", "beta", "gate", "dtype", "det", "fw_zero_filter_state"):
            continue
        if not _same_value(getattr(cfg, f.name), getattr(ref, f.name)):
            return False
    for f in fields(cfg.det):
        if f.name in ("fs", "n_fft"):
            continue
        if not _same_value(getattr(cfg.det, f.name), getattr(ref.det, f.name)):
            return False
    return True


def cm4_setting_name(cfg: "BandNoiseEstimatorConfig") -> str:
    """'legacy', 'first_setting' or 'first_setting_bpf' (historical) when the config's Set B values equal that preset and every other setting is at
    its default, else 'custom'.

    Set B values are compared as they take effect (gate_mode 0/1 = 'g0'/'ncrest'; fields of options that are off are
    ignored). Any other BandNoiseEstimatorConfig or detector field away from its default (W, TTL, force_learn_all,
    det.M_db, fw_zero_filter_state, cap_entry_frames, Set M, ...) gives 'custom' (both presets keep Set M at today's
    values, as the first CM4 deployment does); only dtype, fw_zero_filter_state (precision and filter start, both
    firmware-fidelity options) and the detector's fs / n_fft (copied from the estimator) are not compared. So a run labelled 'legacy' ran today's logic and one labelled 'first_setting' ran the
    new firmware's default.
    """
    if not _non_set_b_at_defaults(cfg):
        return "custom"

    def norm(d: dict) -> dict:
        d = dict(d)
        d["gate.gate_mode"] = _GATE_MODES[d["gate.gate_mode"]]
        d["gate.droop_corr"] = bool(d["gate.droop_corr"])
        if d["gate.gate_mode"] == "g0":                     # the ncrest gate's fields have no effect
            for k in ("crest_c", "warmup_crest", "stale_k", "k_post", "hold_db_per_sub", "k_max", "mt_db",
                      "mt_win", "mt_rank", "crest_signal", "crest_noise_ref", "crest_k", "ratio_alpha"):
                d.pop(f"gate.{k}")
            return d
        if not d["gate.mt_db"]:                             # minimum tracking off
            d.pop("gate.mt_win")
            d.pop("gate.mt_rank")
        if d["gate.crest_noise_ref"] != "fixed":
            d.pop("gate.crest_k")
        if d["gate.crest_noise_ref"] != "ratio":
            d.pop("gate.ratio_alpha")
        return d

    have = norm(cm4_set_b(cfg))
    for name, preset in (("legacy", CM4_LEGACY), ("first_setting", CM4_FIRST_SETTING),
                         ("first_setting_bpf", CM4_FIRST_SETTING_BPF)):
        if have == norm(preset):
            return name
    return "custom"


class NcrestLearningGate:
    """Stateful ncrest learning gate (see NoiseGateConfig). One call per frame: mask(x_bp, n_sub_prev).

    After each call: veto_crest / veto_hold / veto_mt (S bools: subframes kept out by a flagged window's own
    subframes, by a hold only, by minimum tracking only), stale (the stale-floor guard was on) and warm (no floor).
    """

    EPS = 1e-9   # EPS_GATE

    def __init__(self, gate: NoiseGateConfig, *, subframes_per_frame: int, dtype: type = np.float64):
        self.g = gate
        self.S = int(subframes_per_frame)
        self.dtype = dtype
        self.reset()

    def reset(self) -> None:
        dt = self.dtype
        # previous frame's last subframe: (crest peak, band-pass energy, crest-signal energy, crest-signal sum)
        self.prev: Optional[Tuple[Any, Any, Any, Any]] = None
        self.carry = 0                                           # subframes still to mark in the next frame
        self.ehist = np.zeros(0, dtype=dt)                       # recent subframe energies (stale guard)
        self.mthist = np.zeros(0, dtype=dt)                      # recent subframe energies (minimum tracking)
        self.warm = False
        self.stale = False
        self.veto_crest = np.zeros(self.S, dtype=bool)
        self.veto_hold = np.zeros(self.S, dtype=bool)
        self.veto_mt = np.zeros(self.S, dtype=bool)
        self.r_h = dt(0.0)                                       # crest_noise_ref "ratio": EMA of learned subEhpf
        self.r_b = dt(0.0)                                       #   and of learned subE
        self.r_seeded = False                                    # the first learned subframe seeds both EMAs

    def noise_factor(self) -> float:
        """Scale from the band noise energy N_sub to the crest signal's noise energy (crest_noise_ref)."""
        ref = self.g.crest_noise_ref
        if ref == "none":
            return 0.0
        if ref == "fixed":
            return float(self.g.crest_k)
        if ref == "ratio":
            return float(self.r_h / self.r_b) if self.r_b > 0 else 1.0
        return 1.0

    def mask(self, x_bp: np.ndarray, n_sub: float, x_hpf: Optional[np.ndarray] = None,
             subEhpf: Optional[np.ndarray] = None) -> np.ndarray:
        """True = keep this subframe out of noise learning. n_sub = the previous frame's N_sub (0 in warm-up).

        x_bp: band-pass output (energy tests). x_hpf: high-pass output, the crest signal when crest_signal is "hpf".
        subEhpf: high-pass subframe energies, for crest_noise_ref "ratio".
        """
        g, S, dt = self.g, self.S, self.dtype
        sub = x_bp.size // S
        blk = np.asarray(x_bp).astype(dt).reshape(S, sub)
        e = (blk * blk).sum(axis=1, dtype=dt)
        if g.crest_signal == "hpf":
            if x_hpf is None:
                raise ValueError("crest_signal 'hpf' needs the high-pass output")
            cblk = np.asarray(x_hpf).astype(dt).reshape(S, sub)
            ec = (cblk * cblk).sum(axis=1, dtype=dt)
        else:
            cblk, ec = blk, e
        pk, sm = np.abs(cblk).max(axis=1), cblk.sum(axis=1, dtype=dt)
        if self.prev is not None:                                # window straddling the previous frame
            pk, e, ec, sm = (np.concatenate([np.asarray([self.prev[i]], dtype=dt), a])
                             for i, a in enumerate((pk, e, ec, sm)))
        off = pk.size - S
        pk2 = np.maximum(pk[:-1], pk[1:]) ** 2
        win = dt(2 * sub)
        pw, mx = (ec[:-1] + ec[1:]) / win, (sm[:-1] + sm[1:]) / win     # crest-signal window power and mean
        eps = dt(self.EPS)
        plain_hit = pk2 > dt(g.warmup_crest) ** 2 * (pw + eps)
        e_cur = e[off:]
        hist = np.concatenate([self.ehist, e_cur])
        self.ehist = hist[-STALE_WIN:]
        n = dt(n_sub)
        self.warm = bool(n <= 0)
        self.stale = False
        if self.warm:
            hit = plain_hit
        else:
            nn = np.sqrt(n * dt(self.noise_factor()) / dt(sub))    # crest-signal noise amplitude
            den = np.maximum(pw - dt(2.0) * nn * mx + nn * nn, dt(0.0))
            hit = pk2 > dt(g.crest_c) ** 2 * (den + eps)
            if g.stale_k > 0 and hist.size >= STALE_WIN and hist[-STALE_WIN:].min() > dt(g.stale_k) * n:
                self.stale = True
                hit &= plain_hit
        adapt = g.hold_db_per_sub > 0
        kmax = max(int(g.k_post), int(g.k_max) if adapt else 0)
        own = np.zeros(S + kmax + 2, dtype=bool)                 # a flagged window's own subframes
        post = np.zeros(S + kmax + 2, dtype=bool)                # holds (carried from earlier frames or this one)
        post[: min(self.carry, post.size)] = True
        hold = np.full(hit.size, int(g.k_post))
        if adapt and self.warm:                                  # no floor yet: fixed ADAPTIVE_WARMUP_HOLD (spec)
            hold[:] = ADAPTIVE_WARMUP_HOLD
        elif adapt:                                              # hold scaled to the window's height above the floor
            L = dt(10.0) * np.log10(np.maximum(np.maximum(e[:-1], e[1:]), dt(1e-30)) / n)
            hold = np.clip(np.ceil(L / dt(g.hold_db_per_sub)), int(g.k_post), int(g.k_max)).astype(int)
        for j in np.flatnonzero(hit):
            own[max(j - off, 0): j + 2 - off] = True
            post[j + 2 - off: j + 2 - off + int(hold[j])] = True
        m = own | post
        mtv = np.zeros(S, dtype=bool)
        if g.mt_db > 0:                                          # learn only near the recent minimum
            h = np.concatenate([self.mthist, e_cur])
            w, r = int(g.mt_win), int(g.mt_rank)

            def _ref(a: np.ndarray) -> Any:
                return np.partition(a, r - 1)[r - 1] if a.size >= r else a.min()

            mins = np.array([_ref(h[max(0, h.size - S + i - w + 1): h.size - S + i + 1]) for i in range(S)], dtype=dt)
            mtv = e_cur > dt(10.0 ** (g.mt_db / 10.0)) * mins
            self.mthist = h[-(w - 1):] if w > 1 else np.zeros(0, dtype=dt)
        if g.crest_noise_ref == "ratio":                         # learned subframes update r (used from next frame)
            if subEhpf is None:
                raise ValueError("crest_noise_ref 'ratio' needs the high-pass subframe energies")
            a = dt(g.ratio_alpha)
            eh_all = np.asarray(subEhpf).astype(dt)
            for i in np.flatnonzero(~(m[:S] | mtv)):
                eh, eb = eh_all[i], e_cur[i]
                if not self.r_seeded:                            # only the first learned subframe seeds
                    self.r_h, self.r_b, self.r_seeded = eh, eb, True
                else:
                    self.r_h = (dt(1) - a) * self.r_h + a * eh
                    self.r_b = (dt(1) - a) * self.r_b + a * eb
        over = np.flatnonzero(m[S:])
        self.carry = int(over[-1] + 1) if over.size else 0
        self.prev = (pk[-1], e[-1], ec[-1], sm[-1])
        self.veto_crest = own[:S].copy()
        self.veto_hold = post[:S] & ~own[:S]
        self.veto_mt = mtv & ~m[:S]
        return m[:S] | mtv


@dataclass
class BandNoiseFrameOut:
    M_band: float
    E_band: float
    # noise estimate (power) in band for this frame
    N_E: float
    N_E_raw: float
    # per-subframe noise estimates (power)
    N_sub: np.ndarray  # shape (S,)
    subE: np.ndarray  # shape (S,)
    # rain mask used for estimator (True = rain => excluded from noise learning)
    rain_submask: np.ndarray  # shape (S,)
    # Scalar gain and suppressed time-domain output.
    G_mag: float
    M_clean: float
    # Detector / diagnostic outputs.
    fft_rain_frame: bool
    # Raw and suppressed FFT magnitude sums.
    M_band_fft: float = 0.0
    M_clean_fft: float = 0.0

    E_band_fft: float = 0.0
    E_hpf: float = 0.0
    # HPF droop-correction factor applied to M_band_fft / M_clean_fft (1.0 when gate.droop_corr is off).
    droop_ratio: float = 1.0
    # Band FFT magnitude sum of the UNFILTERED input frame on the same legacy bins: firmware's drop_energy_level,
    # the raw histogram's input (disdrometer_process_sample() bins the original buffer, not the HPF output).
    drop_energy_level: float = 0.0
    # Pre-event cap: the uncapped per-subframe estimate (N_raw) and whether the cap set N_sub this frame.
    N_sub_raw: float = 0.0
    cap_active: bool = False
    # The estimator had an estimate this frame (buffer holds W_min entries); the floor the gate used (N_sub_prev).
    estimate_valid: bool = False
    n_sub_prev: float = 0.0
    # ncrest gate: why each subframe was kept out (None in g0 mode), stale-floor guard on.
    veto_crest: Optional[np.ndarray] = None
    veto_hold: Optional[np.ndarray] = None
    veto_mt: Optional[np.ndarray] = None
    stale: bool = False

    # --- Rolling stats snapshot since last read/reset.
    # Buffer-health fields below are intended for external reset/telemetry logic.
    noise_energy_sum: float = 0.0
    rain_energy_sum: float = 0.0
    total_energy_sum: float = 0.0
    noise_frame_count: int = 0
    rain_frame_count: int = 0
    total_frame_count: int = 0
    noise_buffer_valid_count: int = 0
    noise_buffer_min_valid_count: int = 0
    noise_buffer_underflow_frame_count: int = 0
    frames_since_noise_update: int = 0
    noise_learned_subframe_count: int = 0
    noise_replenish_count: int = 0
    noise_effective_q: float = 0.0


# New dataclass for telemetry energy stats
@dataclass
class BandNoiseEnergyStats:
    """
    Accumulated energy statistics since the last reset/read.

    Intended for minute-level telemetry on sensor/edge:
      - total_energy_sum: total inbound band energy observed
      - rain_energy_sum: band energy from frames/subframes classified as rain
      - noise_energy_sum: estimated inbound noise energy from non-rain frames/subframes
      - noise_buffer_min_valid_count / noise_buffer_underflow_frame_count / frames_since_noise_update:
        buffer-health telemetry for external reset logic

    `read_and_reset_energy_stats()` returns these values and clears the accumulator.
    """
    noise_energy_sum: float = 0.0
    rain_energy_sum: float = 0.0
    total_energy_sum: float = 0.0
    noise_frame_count: int = 0
    rain_frame_count: int = 0
    total_frame_count: int = 0
    noise_buffer_valid_count: int = 0
    noise_buffer_min_valid_count: int = 0
    noise_buffer_underflow_frame_count: int = 0
    frames_since_noise_update: int = 0
    noise_learned_subframe_count: int = 0
    noise_replenish_count: int = 0
    noise_effective_q: float = 0.0
    # CM4 proposal, debug_info NC-block additions (counts over the report interval)
    veto_crest_subframe_count: int = 0      # ncrest: subframes kept out by a flagged window
    veto_hold_subframe_count: int = 0       # ncrest: by a hold only
    veto_mt_subframe_count: int = 0         # ncrest: by minimum tracking only
    veto_g0_subframe_count: int = 0         # g0: subframes kept out by NoiseFrameDetector
    stale_frame_count: int = 0              # frames with the stale-floor guard on
    warmup_frame_count: int = 0             # frames decided without a floor (previous estimate 0)
    no_learn_run_max: int = 0               # longest run of frames with nothing learned, within the interval
    gain_floor_frame_count: int = 0         # frames with the gain at the floor
    n_pre: float = 0.0                      # event-entry estimate (0 = not latched or zero)
    n_raw_max: float = 0.0                  # largest uncapped estimate
    n_raw_over_trigger_frame_count: int = 0  # frames with N_raw > N_RAW_TRIGGER_MULT x N_pre (N_pre > 0 only)
    cap_active_frame_count: int = 0         # frames in which the cap set the estimate

    @property
    def noise_energy_mean(self) -> float:
        return self.noise_energy_sum / max(1, self.noise_frame_count)

    @property
    def rain_energy_mean(self) -> float:
        return self.rain_energy_sum / max(1, self.rain_frame_count)

    @property
    def total_energy_mean(self) -> float:
        return self.total_energy_sum / max(1, self.total_frame_count)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "noise_energy_sum": float(self.noise_energy_sum),
            "rain_energy_sum": float(self.rain_energy_sum),
            "total_energy_sum": float(self.total_energy_sum),
            "noise_frame_count": int(self.noise_frame_count),
            "rain_frame_count": int(self.rain_frame_count),
            "total_frame_count": int(self.total_frame_count),
            "noise_buffer_valid_count": int(self.noise_buffer_valid_count),
            "noise_buffer_min_valid_count": int(self.noise_buffer_min_valid_count),
            "noise_buffer_underflow_frame_count": int(self.noise_buffer_underflow_frame_count),
            "frames_since_noise_update": int(self.frames_since_noise_update),
            "noise_learned_subframe_count": int(self.noise_learned_subframe_count),
            "noise_replenish_count": int(self.noise_replenish_count),
            "noise_effective_q": float(self.noise_effective_q),
            "veto_crest_subframe_count": int(self.veto_crest_subframe_count),
            "veto_hold_subframe_count": int(self.veto_hold_subframe_count),
            "veto_mt_subframe_count": int(self.veto_mt_subframe_count),
            "veto_g0_subframe_count": int(self.veto_g0_subframe_count),
            "stale_frame_count": int(self.stale_frame_count),
            "warmup_frame_count": int(self.warmup_frame_count),
            "no_learn_run_max": int(self.no_learn_run_max),
            "gain_floor_frame_count": int(self.gain_floor_frame_count),
            "n_pre": float(self.n_pre),
            "n_raw_max": float(self.n_raw_max),
            "n_raw_over_trigger_frame_count": int(self.n_raw_over_trigger_frame_count),
            "cap_active_frame_count": int(self.cap_active_frame_count),
            "noise_energy_mean": float(self.noise_energy_mean),
            "rain_energy_mean": float(self.rain_energy_mean),
            "total_energy_mean": float(self.total_energy_mean),
        }


@dataclass
class BandNoiseEstimatorConfig:
    fs: int = 11162
    frame_len: int = 512

    # Internal numeric dtype. Use np.float32 on edge for lower memory/CPU cost,
    # or np.float64 for offline analysis/debugging.
    dtype: type = np.float64

    # Optional HPF
    hp_cutoff_hz: float = 350.0
    hp_order: int = 4

    # Primary band used for BPF energy, noise estimation, and M_clean suppression output.
    band_hz: Tuple[float, float] = (400.0, 700.0)
    bpf_order: int = 4

    # Subframes
    subframe_len: int = 128
    subhop: int = 128

    # Noise estimation
    W: int = 30           # quantile window length over recent non-rain subframes
    W_min: int = 10       # warmup valid non-rain subframes required
    # Expire learned noise samples after this many processed frames, even if no
    # new non-rain samples arrive. This prevents stale noise estimates from being
    # held indefinitely when most frames are masked as rain. Set <=0 to disable.
    noise_buffer_ttl_frames: int = 200
    q: float = 0.3       # quantile (Set B band_noise_q; legacy preset / pluvira master 0.30, first setting 0.45)
    ema_alpha: float = 1  # smoothing on quantile result

    # Suppression (Wiener-like)
    beta: float = 1.0
    gain_floor: float = 0.10
    eps: float = 1e-12

    # Optional extra smoothing on final noise estimate (frame-level)
    # Use different "attack" (rise) speeds depending on whether we think it's raining.
    # This helps track mechanical noise quickly while avoiding over-estimating noise during rain.
    ne_attack_alpha_dry: float = 0.15   # fast rise when NOT raining (0.05–0.30 typical)
    ne_attack_alpha_wet: float = 0.02   # slow rise during rain (0.005–0.05 typical)
    ne_release_alpha: float = 0.25      # fast fall (0.10–0.60 typical)
    smooth_N_E: bool = False

    # Learning controls (added for production safety)
    learn_during_rain: bool = False  # If True, also learn from rain subframes (but keep mask for downstream)
    force_learn_all: bool = False    # If True, override all masking and always learn (for experiments)

    # Conservative fallback replenishment for sustained rain / over-masking cases.
    # If no normal non-rain subframes are learned in a frame, optionally push a
    # low-quantile value from all subframes into the noise buffer. This assumes
    # that even during heavy rain, the lower-energy tail contains background/noise-like subframes.
    noise_replenish_from_all_subframes: bool = False
    noise_replenish_q: float = 0.20
    noise_replenish_only_when_buffer_not_full: bool = True

    # Adaptive quantile behavior:
    # q_eff moves toward replenish_q when replenishment is used.
    # Keep this relatively slow to avoid overreacting to isolated replenish frames.
    # q_eff moves back toward normal q when normal learning happens.
    noise_q_adapt_enable: bool = True
    noise_q_replenish_alpha: float = 0.2
    noise_q_normal_alpha: float = 0.1

    # detector config
    det: NoiseFrameDetectorConfig = field(default_factory=NoiseFrameDetectorConfig)

    # Filter state after reset(). False: HPF/BPF states seeded at steady state scaled by the first sample.
    # True: zero states, as firmware (band_noise_dsd_reset() clears filters_init; the CMSIS biquad init zeroes the
    # state). Only the first frames after a reset differ.
    fw_zero_filter_state: bool = False

    # Pre-event cap (gate.cap_mult): N_pre is latched after this many frames from a full reset, the offline stand-in
    # for the end of the 3 s event-entry check (int(3.0 * 11162) // 512 = 65, as the rain_anomaly_analysis cap
    # evaluation). 0 = only when latch_pre_event() is called (streaming use).
    cap_entry_frames: int = 65

    # OTA Set M (CM4 binning: raw / NC histograms, t_nc); used by Cm4DsdAccumulator, not by the estimator itself.
    set_m: Cm4SetMConfig = field(default_factory=Cm4SetMConfig)

    # CM4 noise-learning gate (defaults = today's behaviour, CM4_LEGACY; CM4_FIRST_SETTING = new firmware default)
    gate: NoiseGateConfig = field(default_factory=NoiseGateConfig)

    def validate(self) -> None:
        # Validate quantile
        if self.dtype not in (np.float32, np.float64):
            raise ValueError("dtype must be np.float32 or np.float64")
        if int(self.det.n_fft) != int(self.frame_len):
            raise ValueError("det.n_fft must match frame_len so FFT diagnostics and FFT rain detection use the same spectrum")
        if self.frame_len % self.subframe_len != 0:
            raise ValueError("subframe_len must divide frame_len")
        if not (0.0 < self.q < 1.0):
            raise ValueError("q must be in (0,1)")
        if not (0.0 < self.noise_replenish_q < 1.0):
            raise ValueError("noise_replenish_q must be in (0,1)")
        if not (0.0 < self.noise_q_replenish_alpha <= 1.0):
            raise ValueError("noise_q_replenish_alpha must be in (0,1]")
        if not (0.0 < self.noise_q_normal_alpha <= 1.0):
            raise ValueError("noise_q_normal_alpha must be in (0,1]")
        if self.W <= 0 or self.W_min < 0 or self.W_min > self.W:
            raise ValueError("Need W>0 and 0<=W_min<=W")
        if self.noise_buffer_ttl_frames < 0:
            raise ValueError("noise_buffer_ttl_frames must be >= 0")
        lo, hi = self.band_hz
        if not (0 < lo < hi < 0.5 * self.fs):
            raise ValueError("band_hz out of range")
        legacy_lo_bin, legacy_hi_bin = legacy_band_bins(lo, hi, self.fs, self.frame_len)
        max_bin = self.frame_len // 2
        if not (0 <= legacy_lo_bin <= legacy_hi_bin <= max_bin):
            raise ValueError(
                f"band_hz={self.band_hz} maps to legacy FFT bins ({legacy_lo_bin}, {legacy_hi_bin}), "
                f"which fall outside the valid rfft range [0, {max_bin}] for frame_len={self.frame_len}"
            )
        # Validate smoothing alpha
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("ema_alpha must be in (0, 1]")
        # Validate subhop and frame/subframe length
        if not (isinstance(self.subhop, int) and self.subhop > 0):
            raise ValueError("subhop must be a positive integer")
        if self.frame_len < self.subframe_len:
            raise ValueError("frame_len must be >= subframe_len")
        if (self.frame_len - self.subframe_len) % self.subhop != 0:
            raise ValueError("(frame_len - subframe_len) must be divisible by subhop to yield integer number of subframes")
        self.gate.validate()
        self.set_m.validate()
        if isinstance(self.cap_entry_frames, bool) or not isinstance(self.cap_entry_frames, (int, np.integer)) \
                or self.cap_entry_frames < 0:
            raise ValueError(f"cap_entry_frames must be an integer >= 0, got {self.cap_entry_frames!r}")
        if self.gate.crest_signal == "hpf" and self.hp_cutoff_hz <= 0:
            raise ValueError("crest_signal 'hpf' needs the high-pass filter (hp_cutoff_hz > 0)")
        if self.gate.mode == "ncrest" and (
            self.force_learn_all or self.learn_during_rain or self.noise_replenish_from_all_subframes
        ):
            raise ValueError(
                "gate_mode 'ncrest': the gate's mask is the only learning veto (CM4 proposal); "
                "force_learn_all, learn_during_rain and noise_replenish_from_all_subframes must be off"
            )
        if self.gate.mode == "ncrest" and (
            self.subhop != self.subframe_len or self.frame_len % self.subframe_len != 0
        ):
            raise ValueError(
                "gate_mode 'ncrest' needs non-overlapping subframes that tile the frame (firmware 512 / 128 / 128); "
                f"got frame_len {self.frame_len}, subframe_len {self.subframe_len}, subhop {self.subhop}"
            )

# ----------------------------
# estimator
# ----------------------------
class BandNoiseEstimator:
    """
    - Computes primary-band time-domain energy using a BPF over `band_hz`
    - Computes primary-band subframe energies for causal noise learning
    - Uses detector to decide which subframes are rain and excludes them from normal noise learning
    - Keeps a ring buffer of recent non-rain subframe energies of length W
    - After W_min valid samples, outputs a quantile+EMA noise estimate per subframe
    - Noise per frame = estimated subframe noise energy * number of subframes
    - Computes Wiener-like gain from E_band and N_E
    - Returns M_clean, the suppressed time-domain BPF amplitude
    - Returns M_clean_fft, the suppressed FFT magnitude sum
    """
    def __init__(self, cfg: BandNoiseEstimatorConfig):
        cfg.validate()
        self.cfg = cfg
        self.dtype = cfg.dtype
        self.N = int(cfg.frame_len)
        self.sub_len = int(cfg.subframe_len)
        self.subhop = int(cfg.subhop)
        # Compute number of subframes S to match subhop and usable frame
        self.S = 1 + (self.N - self.sub_len) // self.subhop

        # FFT bins for the configured output band. Uses legacy_band_bins (not
        # hz_to_bin) so M_band_fft/E_band_fft line up with the legacy
        # (non-suppressed) drop_energy_level band - see legacy_band_bins doc.
        lo, hi = cfg.band_hz
        self.band_b0, self.band_b1 = legacy_band_bins(lo, hi, cfg.fs, self.N)

        # Filters
        self.hpf_sos = self._design_hpf(cfg)
        self.hpf_zi: Optional[np.ndarray] = None

        self.bpf_sos = self._design_bpf(cfg)
        self.bpf_zi: Optional[np.ndarray] = None

        self._need_zi_seed = True

        self.N_E_smooth = 0.0

        # Detector
        self.det = NoiseFrameDetector(cfg.det, subframes_per_frame=self.S)

        # Optional ncrest learning gate and HPF droop correction (NoiseGateConfig)
        # (Attribute names are distinct from rain_anomaly_analysis cm4_gated_noise.py's subclass attributes,
        # gate / inv_h / n_sub_prev, so that reference keeps running unchanged on top of this class.)
        self.ncrest_gate = (
            NcrestLearningGate(cfg.gate, subframes_per_frame=self.S, dtype=cfg.dtype)
            if cfg.gate.mode == "ncrest" else None
        )
        self.gate_n_sub_prev = 0.0  # previous frame's per-subframe noise estimate (the gate's floor)
        self.droop_inv_h: Optional[np.ndarray] = None
        if cfg.gate.droop_corr:
            f = np.arange(self.band_b0, self.band_b1 + 1) * cfg.fs / self.N
            if self.hpf_sos is None:
                self.droop_inv_h = np.ones(f.size)
            else:
                # float64 design of the HPF actually applied (same normalised cutoff as _design_hpf)
                w = np.clip(cfg.hp_cutoff_hz / (0.5 * cfg.fs), 1e-6, 0.999)
                hpf64 = spsig.butter(cfg.hp_order, w, btype="highpass", output="sos")
                self.droop_inv_h = 1.0 / np.abs(spsig.sosfreqz(hpf64, worN=f, fs=cfg.fs)[1])
            # firmware holds the 14 constants as float32
            self.droop_inv_h = np.asarray(self.droop_inv_h, dtype=cfg.dtype)
        # Pre-event cap state (gate.cap_mult): None = not latched yet in this event; 0 = no cap for this event.
        self.cap_n_pre: Optional[float] = None
        self._no_learn_run = 0

        # Noise buffer: single continuous subframe stream
        self.W = int(cfg.W)  # number of recent noise samples retained
        self.buf = np.zeros(self.W, dtype=self.dtype)
        self.valid = np.zeros(self.W, dtype=bool)
        self.buf_frame_idx = np.full(self.W, -1, dtype=np.int64)
        self.frame_idx = 0
        self.wr = 0
        self.count_valid = 0
        self.frames_since_noise_update = 0

        # EMA state for scalar noise estimate (per-subframe)
        self.noise_ema = 0.0
        self.noise_effective_q = float(cfg.q)

        # Rolling telemetry accumulator. This is intended to be read once per
        # rain-report interval, then reset via read_and_reset_energy_stats().
        self.energy_stats = BandNoiseEnergyStats()

    @staticmethod
    def _design_hpf(cfg: BandNoiseEstimatorConfig) -> Optional[np.ndarray]:
        if cfg.hp_cutoff_hz <= 0:
            return None
        nyq = 0.5 * cfg.fs
        w = np.clip(cfg.hp_cutoff_hz / nyq, 1e-6, 0.999)
        return spsig.butter(cfg.hp_order, w, btype="highpass", output="sos").astype(cfg.dtype, copy=False)

    @staticmethod
    def _design_bpf(cfg: BandNoiseEstimatorConfig) -> np.ndarray:
        lo, hi = cfg.band_hz
        nyq = 0.5 * cfg.fs
        w1 = np.clip(lo / nyq, 1e-6, 0.999)
        w2 = np.clip(hi / nyq, 1e-6, 0.999)
        if w2 <= w1:
            w2 = min(0.999, w1 + 1e-3)
        return spsig.butter(cfg.bpf_order, [w1, w2], btype="bandpass", output="sos").astype(cfg.dtype, copy=False)

    def reset(self) -> None:
        # full reset for new stream/file
        self.hpf_zi = None
        self.bpf_zi = None
        self._need_zi_seed = True

        self.frame_idx = 0
        self.cap_n_pre = None            # new event: N_pre cleared
        self._no_learn_run = 0
        self.reset_noise_estimator()
        self.reset_energy_stats()
        self.det.reset()
        if self.ncrest_gate is not None:
            self.ncrest_gate.reset()

    def latch_pre_event(self) -> None:
        """End of the event-entry check: latch N_pre = the latest estimate, once per event (cleared by reset()).

        With cap_entry_frames > 0 the estimator calls this itself after that many frames. N_pre = 0 means no cap for
        the whole event (CM4 proposal; the rain_anomaly_analysis reference instead retries after a zero estimate).
        """
        if self.cap_n_pre is None:
            self.cap_n_pre = float(self.gate_n_sub_prev)
            self.energy_stats.n_pre = float(self.cap_n_pre)


    def reset_noise_estimator(self) -> None:
        """
        Reset only the noise-estimator state.

        This intentionally does not reset filter state or detector state, so it can
        be used during a continuous stream when the noise estimate is judged to have
        drifted too far from its recent baseline.
        """
        self.buf[:] = 0.0
        self.valid[:] = False
        self.buf_frame_idx[:] = -1
        # Do not reset frame_idx here. reset_noise_estimator() may be called during
        # a continuous stream; frame_idx is the stream timebase used for TTL aging.
        # Full reset() creates a new stream/file state and already calls this after
        # resetting filter/detector state.
        self.wr = 0
        self.count_valid = 0
        self.frames_since_noise_update = 0
        self.noise_ema = 0.0
        self.noise_effective_q = float(self.cfg.q)
        self.N_E_smooth = 0.0
        # The gate's floor goes too, so the next frame is warm-up.
        self.gate_n_sub_prev = 0.0


    def _push_stream(self, v: float) -> None:
        j = int(self.wr)
        was_valid = bool(self.valid[j])

        self.buf[j] = float(v)
        self.valid[j] = True
        self.buf_frame_idx[j] = int(self.frame_idx)

        if not was_valid:
            self.count_valid += 1

        self.wr = (j + 1) % self.W

    def _expire_stale_noise_samples(self) -> None:
        """
        Expire old noise samples based on processed-frame age.

        This runs even when no new non-rain subframes are learned, so the noise
        estimate cannot remain pinned forever to stale buffer contents.
        """
        ttl = int(self.cfg.noise_buffer_ttl_frames)
        if ttl <= 0 or self.count_valid <= 0:
            return

        ages = int(self.frame_idx) - self.buf_frame_idx
        stale = self.valid & (ages > ttl)
        if not np.any(stale):
            return

        expired = int(np.sum(stale))
        self.valid[stale] = False
        self.buf[stale] = 0.0
        self.buf_frame_idx[stale] = -1
        self.count_valid = max(0, int(self.count_valid) - expired)

    def _estimate_noise_scalar(self) -> float:
        self._expire_stale_noise_samples()

        if int(self.count_valid) < int(self.cfg.W_min):
            # Once stale samples expire below warmup, do not keep a hidden stale
            # EMA value that can leak back in when the buffer refills.
            self.noise_ema = 0.0
            self.N_E_smooth = 0.0
            return 0.0

        vals = self.buf[self.valid]
        if vals.size == 0:
            return 0.0

        q_eff = float(self.noise_effective_q)
        qv = float(np.quantile(vals, q_eff))
        a = float(self.cfg.ema_alpha)
        self.noise_ema = (1.0 - a) * self.noise_ema + a * qv
        return float(self.noise_ema)

    def reset_energy_stats(self) -> None:
        """Clear accumulated telemetry energy statistics (N_pre is event-scoped and stays reported)."""
        self.energy_stats = BandNoiseEnergyStats()
        n_pre = getattr(self, "cap_n_pre", None)
        self.energy_stats.n_pre = float(n_pre) if n_pre else 0.0

    def get_energy_stats(self) -> BandNoiseEnergyStats:
        """Return a snapshot of accumulated telemetry energy statistics without resetting."""
        return dataclasses.replace(self.energy_stats)

    def read_and_reset_energy_stats(self) -> BandNoiseEnergyStats:
        """
        Return accumulated telemetry energy statistics and reset the accumulator.

        Use this at the rain-report boundary, for example once per minute after
        the sensor has prepared its outbound rain-data payload.
        """
        stats = self.get_energy_stats()
        self.reset_energy_stats()
        return stats

    def _update_energy_stats(
        self,
        *,
        subE: np.ndarray,
        rain_submask: np.ndarray,
        total_energy: float,
        noise_energy_est: float,
    ) -> None:
        """
        Update rolling telemetry stats for one processed frame.

        `subE` is the inbound band energy per subframe.
        `rain_submask=True` means the subframe was classified as rain and excluded
        from normal noise learning.
        `noise_energy_est` is the estimator's current total noise estimate for the frame.
        """
        rain_submask = np.asarray(rain_submask, dtype=bool).reshape(-1)
        subE = np.asarray(subE, dtype=self.dtype).reshape(-1)

        if subE.size != rain_submask.size:
            raise ValueError(f"subE and rain_submask must have the same size, got {subE.size} and {rain_submask.size}")

        rain_energy = float(np.sum(subE[rain_submask])) if np.any(rain_submask) else 0.0
        non_rain_energy = float(np.sum(subE[~rain_submask])) if np.any(~rain_submask) else 0.0

        # For telemetry, report the smaller of observed non-rain band energy and
        # the current noise estimate. This avoids reporting more inbound noise
        # energy than was observed in non-rain subframes while still tying the
        # value to the estimator state used for suppression.
        noise_energy = float(min(max(noise_energy_est, 0.0), max(non_rain_energy, 0.0)))

        prev_total_frame_count = int(self.energy_stats.total_frame_count)
        self.energy_stats.total_energy_sum += float(max(total_energy, 0.0))
        self.energy_stats.rain_energy_sum += rain_energy
        self.energy_stats.noise_energy_sum += noise_energy
        self.energy_stats.total_frame_count += 1
        current_valid_count = int(self.count_valid)
        self.energy_stats.noise_buffer_valid_count = current_valid_count
        if prev_total_frame_count == 0:
            self.energy_stats.noise_buffer_min_valid_count = current_valid_count
        else:
            self.energy_stats.noise_buffer_min_valid_count = min(
                int(self.energy_stats.noise_buffer_min_valid_count),
                current_valid_count,
            )
        if current_valid_count < int(self.cfg.W_min):
            self.energy_stats.noise_buffer_underflow_frame_count += 1
        self.energy_stats.frames_since_noise_update = int(self.frames_since_noise_update)
        self.energy_stats.noise_effective_q = float(self.noise_effective_q)

        if bool(np.any(rain_submask)):
            self.energy_stats.rain_frame_count += 1
        else:
            self.energy_stats.noise_frame_count += 1

    def process_frame(self, frame: np.ndarray) -> BandNoiseFrameOut:
        """
        Process a single frame and return band noise estimation and diagnostics.
        """
        self.frame_idx += 1

        cfg = self.cfg
        x = np.asarray(frame, dtype=self.dtype)
        if x.ndim != 1 or x.size != self.N:
            raise ValueError(f"frame must be 1-D length {self.N}")
        # Raw path (legacy DSD): band magnitude sum of the unfiltered frame, as device_dsd_processing_emulator.
        drop_energy_level = float(np.abs(np.fft.rfft(x))[self.band_b0:self.band_b1 + 1].sum(dtype=self.dtype))

        # seed filter states
        if self._need_zi_seed:
            x0 = 0.0 if cfg.fw_zero_filter_state else (float(x[0]) if x.size else 0.0)
            if self.hpf_sos is not None:
                self.hpf_zi = spsig.sosfilt_zi(self.hpf_sos).astype(self.dtype, copy=False) * self.dtype(x0)
            self.bpf_zi = spsig.sosfilt_zi(self.bpf_sos).astype(self.dtype, copy=False) * self.dtype(x0)
            self._need_zi_seed = False

        # HPF
        if self.hpf_sos is not None:
            assert self.hpf_zi is not None
            x, self.hpf_zi = spsig.sosfilt(self.hpf_sos, x, zi=self.hpf_zi)
            x = np.asarray(x, dtype=self.dtype)
            self.hpf_zi = np.asarray(self.hpf_zi, dtype=self.dtype)

        # HPF frame energy (diagnostic)
        E_hpf_frame = float(np.sum(x * x))

        # HPF subframe energies (Ehpf per subframe)
        subs_hpf = _frame_view(x, self.sub_len, self.subhop)
        if subs_hpf.shape[0] == 0:
            subEhpf = np.asarray([float(np.sum(x * x))], dtype=self.dtype)
            subEhpf = np.pad(subEhpf, (0, self.S - subEhpf.size), mode="edge")
        else:
            subEhpf = np.sum(subs_hpf * subs_hpf, axis=1).astype(self.dtype)
            if subEhpf.size < self.S:
                subEhpf = np.pad(subEhpf, (0, self.S - subEhpf.size), mode="edge")
            elif subEhpf.size > self.S:
                subEhpf = subEhpf[:self.S]

        # FFT spectrum used for three purposes:
        #   1) FFT-domain rain/noise-frame decision
        #   2) Raw FFT metrics M_band_fft/E_band_fft
        #   3) Suppressed FFT magnitude sum M_clean_fft
        #
        # G_mag is estimated from time-domain BPF energy and applied uniformly
        # to the FFT magnitude sum over the configured band.
  
        X = np.fft.rfft(x, n=cfg.det.n_fft)
        P_fft = X.real * X.real + X.imag * X.imag
        mag = np.abs(X)
        band_slice = slice(self.band_b0, self.band_b1 + 1)
        Mb_fft = float(np.sum(mag[band_slice]))
        Eb_fft = float(np.sum(P_fft[band_slice]))

        # BPF for time-domain band subframe energies (subE)
        assert self.bpf_zi is not None
        x_bp, self.bpf_zi = spsig.sosfilt(self.bpf_sos, x, zi=self.bpf_zi)
        x_bp = np.asarray(x_bp, dtype=self.dtype)
        self.bpf_zi = np.asarray(self.bpf_zi, dtype=self.dtype)

        # Time-domain band energy for this FFT frame (this is the scale used by subE/N_E)
        # This makes Eb directly comparable to N_E_raw (both are sum(x^2) energies).
        Eb = float(np.sum(x_bp * x_bp))

        # Primary-band amplitude-like metric used for the cleaned output.
        # Keep it consistent with Eb's time-domain scale; do not mix with FFT magnitude sums.
        Mb = float(np.sqrt(max(Eb, 0.0)))

        # BPF subframe energies (subE)
        subs = _frame_view(x_bp, self.sub_len, self.subhop)
        if subs.shape[0] == 0:
            subE = np.asarray([float(np.sum(x_bp * x_bp))], dtype=self.dtype)
            subE = np.pad(subE, (0, self.S - subE.size), mode="edge")
        else:
            subE = np.sum(subs * subs, axis=1).astype(self.dtype)
            if subE.size < self.S:
                subE = np.pad(subE, (0, self.S - subE.size), mode="edge")
            elif subE.size > self.S:
                subE = subE[:self.S]

        # Detector uses FFT power for frame-level rain/noise decision and subEhpf
        # for time-domain subframe rain detection.
        fft_rain_frame, rain_submask = self.det.process_frame(
            x,
            subE,
            subEhpf=subEhpf,
            fft_power=P_fft,
        )
        # ncrest mode: the gate decides which subframes are learned; the detector above still gives fft_rain_frame.
        n_sub_prev = float(self.gate_n_sub_prev)
        if self.ncrest_gate is not None:
            rain_submask = self.ncrest_gate.mask(x_bp, n_sub_prev, x_hpf=x, subEhpf=subEhpf)

        # HPF droop correction of the output-band FFT magnitudes (applied to M_band_fft / M_clean_fft below).
        droop_ratio = 1.0
        if self.droop_inv_h is not None:
            band_mag = np.sqrt(np.asarray(P_fft[band_slice], dtype=self.dtype))   # sqrt(re^2 + im^2), as CMSIS
            s = band_mag.sum(dtype=self.dtype)
            droop_ratio = float((band_mag * self.droop_inv_h).sum(dtype=self.dtype) / s) if s > 0 else 1.0

        # Expire stale noise samples before deciding whether fallback replenishment
        # is needed; otherwise a full-but-stale buffer can suppress replenishment.
        self._expire_stale_noise_samples()

        # --- Learning logic (production): decide which subframes to use for noise learning
        # Learn noise only from non-rain subframes (default).
        # If force_learn_all=True, always learn (useful for debugging/scale checks).
        # If learn_during_rain=True, learn from all subframes even if raining, but keep the mask for downstream.
        if bool(cfg.force_learn_all) or bool(cfg.learn_during_rain):
            learn_mask = np.ones(self.S, dtype=bool)
        else:
            learn_mask = ~rain_submask

        learned_count = 0
        for s in range(self.S):
            if bool(learn_mask[s]):
                self._push_stream(float(max(subE[s], cfg.eps)))
                learned_count += 1

        replenish_count = 0
        buffer_not_full = int(self.count_valid) < int(self.W)
        should_replenish = (
            bool(cfg.noise_replenish_from_all_subframes)
            and learned_count == 0
            and ((not bool(cfg.noise_replenish_only_when_buffer_not_full)) or buffer_not_full)
        )
        if should_replenish:
            q_noise = float(np.quantile(np.asarray(subE, dtype=self.dtype), float(cfg.noise_replenish_q)))
            self._push_stream(float(max(q_noise, cfg.eps)))
            replenish_count = 1

        self.energy_stats.noise_learned_subframe_count += int(learned_count)
        self.energy_stats.noise_replenish_count += int(replenish_count)
        if (learned_count + replenish_count) > 0:
            self.frames_since_noise_update = 0
        else:
            self.frames_since_noise_update += 1
        self._no_learn_run = 0 if (learned_count + replenish_count) > 0 else self._no_learn_run + 1

        # --- Adaptive q update ---
        if bool(cfg.noise_q_adapt_enable):
            if replenish_count > 0:
                self.noise_effective_q = (
                    (1.0 - cfg.noise_q_replenish_alpha) * self.noise_effective_q
                    + cfg.noise_q_replenish_alpha * cfg.noise_replenish_q
                )
            if learned_count > 0:
                self.noise_effective_q = (
                    (1.0 - cfg.noise_q_normal_alpha) * self.noise_effective_q
                    + cfg.noise_q_normal_alpha * cfg.q
                )
            self.noise_effective_q = float(np.clip(
                self.noise_effective_q,
                1e-6,
                1.0 - 1e-6,
            ))

        N_sub_scalar = self._estimate_noise_scalar()  # noise per-subframe energy (N_raw)
        estimate_valid = int(self.count_valid) >= int(cfg.W_min)
        N_raw = float(N_sub_scalar)
        cap_active = False
        if cfg.gate.cap_mult > 0 and self.cap_n_pre:           # pre-event cap: N_eff = min(N_raw, cap x N_pre)
            ceil = float(self.dtype(cfg.gate.cap_mult) * self.dtype(self.cap_n_pre))
            if N_raw > ceil:
                N_sub_scalar, cap_active = ceil, True
        N_sub = np.full(self.S, N_sub_scalar, dtype=self.dtype)
        N_E_raw = float(self.S * N_sub_scalar)
        self.gate_n_sub_prev = float(N_sub[0])                 # N_eff latched as the next frame's floor
        if cfg.cap_entry_frames > 0 and self.cap_n_pre is None and self.frame_idx >= int(cfg.cap_entry_frames):
            self.latch_pre_event()

        # Optional: outer smoothing on total noise (asymmetric EMA)
        #  - Rising (attack): fast when NOT raining, slow when raining
        #  - Falling (release): fast
        if bool(cfg.smooth_N_E):
            dn = float(cfg.ne_release_alpha)

            # Treat as "raining" if FFT says rain or any subframe is marked as rain
            is_raining = bool(fft_rain_frame) or bool(np.any(rain_submask))
            up = float(cfg.ne_attack_alpha_wet if is_raining else cfg.ne_attack_alpha_dry)

            # choose alpha based on direction
            a = up if N_E_raw > self.N_E_smooth else dn

            # EMA
            self.N_E_smooth = (1.0 - a) * self.N_E_smooth + a * N_E_raw
            N_E = float(self.N_E_smooth)
        else:
            N_E = N_E_raw

        # Update rolling telemetry stats after rain/noise classification and
        # after the current frame's noise estimate has been produced.
        self._update_energy_stats(
            subE=subE,
            rain_submask=rain_submask,
            total_energy=Eb,
            noise_energy_est=N_E,
        )
        st, gt = self.energy_stats, self.ncrest_gate
        if gt is not None:
            st.veto_crest_subframe_count += int(gt.veto_crest.sum())
            st.veto_hold_subframe_count += int(gt.veto_hold.sum())
            st.veto_mt_subframe_count += int(gt.veto_mt.sum())
            st.stale_frame_count += int(gt.stale)
        else:
            st.veto_g0_subframe_count += int(np.count_nonzero(~learn_mask))   # actually kept out of learning
        st.warmup_frame_count += int(n_sub_prev <= 0.0)
        st.no_learn_run_max = max(int(st.no_learn_run_max), min(int(self._no_learn_run), int(st.total_frame_count)))
        st.n_raw_max = max(float(st.n_raw_max), N_raw)
        if self.cap_n_pre:
            st.n_raw_over_trigger_frame_count += int(N_raw > N_RAW_TRIGGER_MULT * float(self.cap_n_pre))
        st.cap_active_frame_count += int(cap_active)

        # Wiener-like gain using primary-band energy Eb and estimated noise energy N_E.
        # M_clean is the required noise-suppressed amplitude-like output for this band.
        num = max(Eb - cfg.beta * N_E, 0.0)
        den = Eb + cfg.eps
        G_pow = num / den
        G_mag = float(np.sqrt(np.clip(G_pow, 0.0, 1.0)))
        G_mag = float(np.clip(G_mag, cfg.gain_floor, 1.0))
        st.gain_floor_frame_count += int(G_mag <= cfg.gain_floor)
        M_clean = float(Mb * G_mag)
        M_clean_fft = float(Mb_fft * G_mag)
        if droop_ratio != 1.0:
            Mb_fft = float(Mb_fft * droop_ratio)
            M_clean_fft = float(M_clean_fft * droop_ratio)

        # Return output, including diagnostics
        return BandNoiseFrameOut(
            M_band=Mb,
            E_band=Eb,
            N_E=N_E,
            N_E_raw=N_E_raw,
            N_sub=N_sub,
            subE=subE.copy(),
            rain_submask=rain_submask,
            G_mag=G_mag,
            M_clean=M_clean,
            fft_rain_frame=bool(fft_rain_frame),
            M_band_fft=Mb_fft,
            M_clean_fft=M_clean_fft,
            E_band_fft=Eb_fft,
            E_hpf=E_hpf_frame,
            droop_ratio=droop_ratio,
            drop_energy_level=drop_energy_level,
            N_sub_raw=N_raw,
            cap_active=cap_active,
            estimate_valid=bool(estimate_valid),
            n_sub_prev=n_sub_prev,
            veto_crest=None if gt is None else gt.veto_crest.copy(),
            veto_hold=None if gt is None else gt.veto_hold.copy(),
            veto_mt=None if gt is None else gt.veto_mt.copy(),
            stale=False if gt is None else bool(gt.stale),
            noise_energy_sum=float(self.energy_stats.noise_energy_sum),
            rain_energy_sum=float(self.energy_stats.rain_energy_sum),
            total_energy_sum=float(self.energy_stats.total_energy_sum),
            noise_frame_count=int(self.energy_stats.noise_frame_count),
            rain_frame_count=int(self.energy_stats.rain_frame_count),
            total_frame_count=int(self.energy_stats.total_frame_count),
            noise_buffer_valid_count=int(self.count_valid),
            noise_buffer_min_valid_count=int(self.energy_stats.noise_buffer_min_valid_count),
            noise_buffer_underflow_frame_count=int(self.energy_stats.noise_buffer_underflow_frame_count),
            frames_since_noise_update=int(self.frames_since_noise_update),
            noise_learned_subframe_count=int(self.energy_stats.noise_learned_subframe_count),
            noise_replenish_count=int(self.energy_stats.noise_replenish_count),
            noise_effective_q=float(self.noise_effective_q),
        )