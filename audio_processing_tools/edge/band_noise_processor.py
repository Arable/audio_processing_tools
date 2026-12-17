# audio_processing_tools/edge/band_noise_processor.py

from __future__ import annotations

from dataclasses import fields
from typing import Any, Dict, Tuple
import numpy as np

from .band_noise_estimator import (
    BandNoiseEstimator,
    BandNoiseEstimatorConfig,
    NoiseFrameDetectorConfig,
    NoiseGateConfig,
    cm4_set_b,
    cm4_setting_name,
)

class BandNoiseEstimatorProcessor:
    """
    Offline / batch adapter for BandNoiseEstimator.

    Fits into audio_processing_framework:
      - input: full ndarray (mono)
      - output: (results_dict, state_dict)
    """

    def __init__(self, name: str = "band_noise", mode: str = "fft"):
        # Keep mode for backward compatibility with harness configs,
        # but it is not used by the new estimator.
        self.name = name
        self.mode = (mode or "fft").lower().strip()

    # ------------------------
    # Config builder
    # ------------------------
    def _build_config(self, params: Dict[str, Any]) -> BandNoiseEstimatorConfig:
        """
        Build BandNoiseEstimatorConfig from params dict.
        We accept both 'fs' and framework-style 'sample_rate'.

        Also supports nested detector and noise-gate overrides via dotted keys:
          det.M_db, det.N_db, det.D_db, det.k_subframes, det.primary_hz, det.rain_bands_hz
          gate.gate_mode, gate.crest_c, gate.k_post, ... (NoiseGateConfig; presets CM4_LEGACY = the default,
          CM4_FIRST_SETTING = the new firmware's default). results/state["cm4_setting"] names what ran.
        Unknown det./gate. keys raise, so a misspelt Set B field cannot fall back to its default silently.
        """
        cfg = BandNoiseEstimatorConfig()
        # Backward compat: older BandNoiseEstimatorConfig may not have det yet.
        if not hasattr(cfg, "det") or cfg.det is None:
            cfg.det = NoiseFrameDetectorConfig()

        def _normalize_dtype(value: Any) -> type:
            if value in (np.float32, "float32", "np.float32"):
                return np.float32
            if value in (np.float64, "float64", "np.float64"):
                return np.float64
            return value

        # 1) Apply direct overrides for known cfg attributes
        for k, v in params.items():
            if k.startswith("det."):
                # support nested detector overrides like det.M_db, det.primary_hz, etc.
                subk = k.split(".", 1)[1]
                if hasattr(cfg.det, subk):
                    setattr(cfg.det, subk, v)
                continue
            if k.startswith("gate."):
                subk = k.split(".", 1)[1]
                if subk not in {f.name for f in fields(NoiseGateConfig)}:
                    raise ValueError(f"unknown noise-gate parameter {k!r}")
                setattr(cfg.gate, subk, v)
                continue

            if hasattr(cfg, k):
                if k == "dtype":
                    v = _normalize_dtype(v)
                setattr(cfg, k, v)

        # 2) Prefer framework global sample_rate if provided
        if "sample_rate" in params:
            cfg.fs = int(params["sample_rate"])
        elif "fs" in params:
            cfg.fs = int(params["fs"])

        # keep detector consistent with estimator
        cfg.det.fs = int(cfg.fs)
        cfg.det.n_fft = int(cfg.frame_len)

        cfg.validate()
        return cfg

    # ------------------------
    # Framework entry point
    # ------------------------
    def run(
        self,
        audio_data: np.ndarray,
        params: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:

        cfg = self._build_config(params)
        dtype = cfg.dtype

        x = np.asarray(audio_data, dtype=dtype)
        if x.ndim != 1 or x.size == 0:
            raise ValueError("audio_data must be non-empty mono ndarray")

        fs = int(cfg.fs)
        N = int(cfg.frame_len)

        # framework often uses hop = frame_len; allow override
        hop = int(params.get("hop", N))
        if hop <= 0:
            raise ValueError("hop must be positive")
        if hop != N:
            raise ValueError(
                "BandNoiseEstimatorProcessor requires hop == frame_len because "
                "BandNoiseEstimator keeps streaming IIR filter state across frames. "
                f"Got hop={hop}, frame_len={N}."
            )

        # Subframe count must match estimator logic: S = 1 + (N - sub_len)//subhop
        sub_len = int(cfg.subframe_len)
        subhop = int(cfg.subhop)
        if sub_len <= 0 or subhop <= 0:
            raise ValueError("subframe_len and subhop must be positive")
        if sub_len > N:
            raise ValueError("subframe_len cannot exceed frame_len")
        if (N - sub_len) % subhop != 0:
            raise ValueError(
                f"Subframes do not tile frame cleanly: (frame_len - subframe_len) % subhop must be 0; got "
                f"(N={N} - sub_len={sub_len}) % subhop={subhop} = {(N - sub_len) % subhop}"
            )
        S = 1 + (N - sub_len) // subhop

        n_frames = 1 + (len(x) - N) // hop if len(x) >= N else 0
        times_s = (np.arange(n_frames, dtype=np.float64) * hop) / fs

        empty_energy_stats = {
            "noise_energy_sum": 0.0,
            "rain_energy_sum": 0.0,
            "total_energy_sum": 0.0,
            "noise_frame_count": 0,
            "rain_frame_count": 0,
            "total_frame_count": 0,
            "noise_buffer_valid_count": 0,
            "noise_learned_subframe_count": 0,
            "noise_replenish_count": 0,
            "noise_effective_q": float(cfg.q),
            "noise_energy_mean": 0.0,
            "rain_energy_mean": 0.0,
            "total_energy_mean": 0.0,
        }

        # Which CM4 setting ran: "legacy" (today's firmware, the default), "first_setting" or "custom".
        cm4_setting = cm4_setting_name(cfg)
        set_b = cm4_set_b(cfg)

        if n_frames == 0:
            results = {
                "processor": self.name,
                "mode": self.mode,
                "cm4_setting": cm4_setting,
                "n_frames": 0,
                "M_clean_med": np.nan,
                "M_clean_fft_med": np.nan,
                "noise_E_med": np.nan,
                "gain_med": np.nan,
                "noise_effective_q_last": np.nan,
                "noise_effective_q_med": np.nan,
                "fft_rain_frac": np.nan,
                **{f"energy_stats__{k}": v for k, v in empty_energy_stats.items()},
            }
            state: Dict[str, Any] = {
                "processor": self.name,
                "mode": self.mode,
                "cm4_setting": cm4_setting,
                "cm4_set_b": set_b,
                "times_s": times_s,
                "M_band": np.zeros(0, dtype=dtype),
                "E_band": np.zeros(0, dtype=dtype),
                "N_E": np.zeros(0, dtype=dtype),
                "N_E_raw": np.zeros(0, dtype=dtype),
                "subE": np.zeros((0, S), dtype=dtype),
                "N_sub": np.zeros((0, S), dtype=dtype),
                "rain_submask": np.zeros((0, S), dtype=bool),
                "fft_rain_frame": np.zeros(0, dtype=bool),
                "G_mag": np.zeros(0, dtype=dtype),
                "noise_effective_q": np.zeros(0, dtype=dtype),
                "M_clean": np.zeros(0, dtype=dtype),
                "M_band_fft": np.zeros(0, dtype=dtype),
                "M_clean_fft": np.zeros(0, dtype=dtype),
                "E_band_fft": np.zeros(0, dtype=dtype),
                "E_hpf": np.zeros(0, dtype=dtype),
                "droop_ratio": np.zeros(0, dtype=np.float64),
                "config": cfg,
                "energy_stats": empty_energy_stats,
            }
            if bool(params.get("include_audio_in_state", False)):
                state["x_in"] = x.copy()
            return results, state

        # Allocate outputs (new API)
        M_band = np.zeros(n_frames, dtype=dtype)
        E_band = np.zeros(n_frames, dtype=dtype)
        subE = np.zeros((n_frames, S), dtype=dtype)
        N_E = np.zeros(n_frames, dtype=dtype)
        N_E_raw = np.zeros(n_frames, dtype=dtype)
        G_mag = np.zeros(n_frames, dtype=dtype)
        M_clean = np.zeros(n_frames, dtype=dtype)
        noise_effective_q = np.zeros(n_frames, dtype=dtype)
        M_band_fft = np.zeros(n_frames, dtype=dtype)
        M_clean_fft = np.zeros(n_frames, dtype=dtype)
        E_band_fft = np.zeros(n_frames, dtype=dtype)
        E_hpf = np.zeros(n_frames, dtype=dtype)
        droop_ratio = np.ones(n_frames, dtype=np.float64)

        fft_rain_frame = np.zeros(n_frames, dtype=bool)

        rain_submask = np.zeros((n_frames, S), dtype=bool)
        N_sub = np.zeros((n_frames, S), dtype=dtype)

        # Streaming loop
        est = BandNoiseEstimator(cfg)
        if hasattr(est, "reset"):
            est.reset()
        elif hasattr(est, "reset_for_new_stream"):
            est.reset_for_new_stream()

        for i in range(n_frames):
            frame = x[i * hop : i * hop + N]

            out = est.process_frame(frame)

            M_band[i] = out.M_band
            E_band[i] = out.E_band
            N_E[i] = out.N_E
            N_E_raw[i] = out.N_E_raw
            G_mag[i] = out.G_mag
            M_clean[i] = out.M_clean
            noise_effective_q[i] = out.noise_effective_q
            M_band_fft[i] = out.M_band_fft
            M_clean_fft[i] = out.M_clean_fft
            E_band_fft[i] = out.E_band_fft
            E_hpf[i] = out.E_hpf
            droop_ratio[i] = out.droop_ratio

            # Defensive shape checks (helps catch config / estimator mismatches)
            if out.subE.shape[0] != S:
                raise ValueError(f"Estimator returned subE length {out.subE.shape[0]} but expected S={S}")
            if out.rain_submask.shape[0] != S:
                raise ValueError(f"Estimator returned rain_submask length {out.rain_submask.shape[0]} but expected S={S}")
            if out.N_sub.shape[0] != S:
                raise ValueError(f"Estimator returned N_sub length {out.N_sub.shape[0]} but expected S={S}")

            subE[i, :] = out.subE
            fft_rain_frame[i] = bool(out.fft_rain_frame)
            rain_submask[i, :] = out.rain_submask
            N_sub[i, :] = out.N_sub

        energy_stats = est.get_energy_stats().as_dict() if hasattr(est, "get_energy_stats") else {}

        # Summary (used by results_df)
        results = {
            "processor": self.name,
            "mode": self.mode,  # kept for backward compatibility
            "cm4_setting": cm4_setting,
            "n_frames": int(n_frames),
            "M_clean_med": float(np.median(M_clean)),
            "M_clean_fft_med": float(np.median(M_clean_fft)),
            "noise_E_med": float(np.median(N_E)),
            "gain_med": float(np.median(G_mag)) if n_frames else np.nan,
            "noise_effective_q_last": float(noise_effective_q[-1]) if n_frames else np.nan,
            "noise_effective_q_med": float(np.median(noise_effective_q)) if n_frames else np.nan,
            "fft_rain_frac": float(np.mean(fft_rain_frame)) if n_frames else np.nan,
            **{f"energy_stats__{k}": v for k, v in energy_stats.items()},
        }

        # Full debug state (used by tuning / plots)
        state: Dict[str, Any] = {
            "processor": self.name,
            "mode": self.mode,
            "cm4_setting": cm4_setting,
            "cm4_set_b": set_b,
            "times_s": times_s,

            "M_band": M_band,
            "E_band": E_band,
            "N_E": N_E,
            "N_E_raw": N_E_raw,
            "subE": subE,
            "N_sub": N_sub,
            "rain_submask": rain_submask,
            "fft_rain_frame": fft_rain_frame,

            "G_mag": G_mag,
            "M_clean": M_clean,
            "noise_effective_q": noise_effective_q,
            "M_band_fft": M_band_fft,
            "M_clean_fft": M_clean_fft,
            "E_band_fft": E_band_fft,
            "E_hpf": E_hpf,
            "droop_ratio": droop_ratio,

            "config": cfg,
            "energy_stats": energy_stats,
        }

        # Optional: include the (possibly truncated) input audio in state for plotting
        if bool(params.get("include_audio_in_state", False)):
            state["x_in"] = x.copy()

        return results, state