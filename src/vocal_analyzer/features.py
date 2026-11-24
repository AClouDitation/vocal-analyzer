"""Frame-based acoustic DSP feature extraction for singing voice analysis.

Designed with pure NumPy/SciPy operations and frame-wise processing so the core
algorithms (YIN pitch, harmonic spectral tilt, Praat-style HNR, CPP) can be
ported cleanly to real-time C++ / VST later.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_note(midi: float) -> str:
    rounded = int(round(midi))
    name = NOTE_NAMES[rounded % 12]
    octave = (rounded // 12) - 1
    return f"{name}{octave}"


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """Frame and DSP parameters."""

    sr: int = 22050
    frame_size: int = 1024
    hop_size: int = 441  # 20 ms at 22050 Hz
    n_fft: int = 4096
    f0_min: float = 70.0
    f0_max: float = 1100.0
    yin_threshold: float = 0.18
    yin_max_aperiodicity: float = 0.38
    silence_dbfs: float = -48.0
    relative_silence_db: float = -36.0


@dataclass(slots=True)
class FrameFeatures:
    """Acoustic features for a single analysis frame."""

    time_s: float
    voiced: bool
    rms_db: float
    rms_rel_db: float
    f0_hz: float | None = None
    midi: float | None = None
    note: str | None = None
    yin_aperiodicity: float = 1.0
    h1_h2_db: float | None = None
    h1_a3_db: float | None = None
    spectral_slope_db_oct: float | None = None
    hnr_db: float | None = None
    cpp_db: float | None = None
    hf_ratio: float = 0.0
    noise_hf_ratio: float = 0.0
    edge_core_db: float = 0.0
    spectral_centroid_hz: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _parabolic_interp(y_prev: float, y_curr: float, y_next: float) -> float:
    denom = y_prev - 2.0 * y_curr + y_next
    if abs(denom) < 1e-12:
        return 0.0
    delta = 0.5 * (y_prev - y_next) / denom
    return float(np.clip(delta, -0.5, 0.5))


def _yin_pitch(
    frame: np.ndarray,
    sr: int,
    tau_min: int,
    tau_max: int,
    threshold: float,
    max_aperiodicity: float,
) -> tuple[float | None, float]:
    """Compute F0 (Hz) and YIN aperiodicity using FFT-accelerated CMND."""
    n = frame.size
    w = n // 2
    fft_size = 1 << (n - 1).bit_length() * 1
    if fft_size < n + w:
        fft_size *= 2

    x = frame.astype(np.float64) - float(np.mean(frame))
    a = x[:w]
    energy_a = float(np.dot(a, a))
    if energy_a < 1e-12:
        return None, 1.0

    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(x * x, out=cs[1:])
    energy_b = cs[w : w + w] - cs[:w]

    # Cross-correlation sum_{j=0}^{W-1} x[j] * x[j + tau]
    r_ab = np.fft.irfft(
        np.conj(np.fft.rfft(a, n=fft_size)) * np.fft.rfft(x, n=fft_size),
        n=fft_size,
    )[:w]

    diff = np.maximum(energy_a + energy_b - 2.0 * r_ab, 0.0)
    cmnd = np.ones(w, dtype=np.float64)
    cumsum_diff = np.cumsum(diff[1:])
    lags = np.arange(1, w, dtype=np.float64)
    denom = np.where(cumsum_diff > 1e-12, cumsum_diff, 1e-12)
    cmnd[1:] = diff[1:] * lags / denom

    search = cmnd[tau_min : tau_max + 1]
    if search.size < 3:
        return None, 1.0

    # First local minimum under threshold (standard YIN octave-error avoidance).
    # If breathy/noisy phonation prevents dipping below `threshold`, pick the
    # first local minimum close to the global minimum to avoid 2x/3x/4x subharmonics.
    tau_rel: int | None = None
    below = np.flatnonzero(search < threshold)
    if below.size > 0:
        idx = int(below[0])
        while idx + 1 < search.size and search[idx + 1] <= search[idx]:
            idx += 1
        tau_rel = idx
    else:
        global_min = float(np.min(search))
        near_min_thresh = min(max_aperiodicity, global_min + 0.08)
        for idx in range(1, search.size - 1):
            val = float(search[idx])
            if val <= near_min_thresh and val <= search[idx - 1] and val <= search[idx + 1]:
                tau_rel = idx
                break
        if tau_rel is None:
            tau_rel = int(np.argmin(search))

    tau = tau_min + tau_rel
    aper = float(np.clip(cmnd[tau], 0.0, 1.0))
    if aper > max_aperiodicity:
        return None, aper

    if 1 <= tau < w - 1:
        tau_refined = tau + _parabolic_interp(
            float(cmnd[tau - 1]),
            float(cmnd[tau]),
            float(cmnd[tau + 1]),
        )
    else:
        tau_refined = float(tau)

    if tau_refined <= 0:
        return None, aper
    return float(sr / tau_refined), aper


def _compute_hnr_db(
    frame: np.ndarray,
    window: np.ndarray,
    win_ac: np.ndarray,
    sr: int,
    f0_hz: float,
    fft_size: int,
) -> float:
    """Praat-style window-corrected normalized autocorrelation HNR in dB."""
    w = frame.size // 2
    xw = (frame.astype(np.float64) - float(np.mean(frame))) * window
    spec = np.fft.rfft(xw, n=fft_size)
    ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=fft_size)[:w]
    if ac[0] <= 1e-12:
        return -5.0

    ac_norm = (ac / ac[0]) / np.maximum(win_ac[:w], 1e-6)
    t0 = sr / f0_hz
    lo = max(2, int(round(t0 * 0.88)))
    hi = min(w - 2, int(round(t0 * 1.12)))
    if hi <= lo:
        return -5.0

    peak_idx = lo + int(np.argmax(ac_norm[lo : hi + 1]))
    r_max = float(ac_norm[peak_idx])
    if 1 <= peak_idx < w - 1:
        delta = _parabolic_interp(
            float(ac_norm[peak_idx - 1]),
            float(ac_norm[peak_idx]),
            float(ac_norm[peak_idx + 1]),
        )
        # Parabolic peak value refinement
        y0, y1, y2 = (
            float(ac_norm[peak_idx - 1]),
            float(ac_norm[peak_idx]),
            float(ac_norm[peak_idx + 1]),
        )
        r_max = y1 - 0.25 * (y0 - y2) * delta

    r_clipped = float(np.clip(r_max, 1e-4, 0.9995))
    hnr = 10.0 * math.log10(r_clipped / (1.0 - r_clipped))
    return float(np.clip(hnr, -5.0, 35.0))


def _compute_cpp_db(
    mag_db: np.ndarray,
    n_fft: int,
    q_min: int,
    q_max: int,
) -> float:
    """Compute Praat/Hillenbrand-style power Cepstral Peak Prominence (CPP) in dB."""
    cep = np.fft.irfft(mag_db, n=n_fft)
    cep_power_db = 10.0 * np.log10(cep * cep + 1e-12)
    region = cep_power_db[q_min : q_max + 1]
    if region.size < 4:
        return 0.0

    x = np.arange(region.size, dtype=np.float64)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(region))
    dx = x - x_mean
    denom = float(np.dot(dx, dx)) + 1e-12
    slope = float(np.dot(dx, region - y_mean)) / denom
    intercept = y_mean - slope * x_mean

    peak_idx = int(np.argmax(region))
    trend_at_peak = slope * peak_idx + intercept
    return float(max(0.0, region[peak_idx] - trend_at_peak))


def _extract_harmonic_db(
    mag_db: np.ndarray,
    freqs: np.ndarray,
    target_hz: float,
    rel_tol: float = 0.08,
) -> float | None:
    """Find peak magnitude (dB) near a target harmonic frequency."""
    nyquist = float(freqs[-1])
    if target_hz <= 0 or target_hz >= nyquist * 0.97:
        return None
    df = float(freqs[1] - freqs[0])
    half_bw = max(df * 2.0, target_hz * rel_tol)
    lo = max(1, int(math.floor((target_hz - half_bw) / df)))
    hi = min(mag_db.size - 2, int(math.ceil((target_hz + half_bw) / df)))
    if hi <= lo:
        return None

    idx = lo + int(np.argmax(mag_db[lo : hi + 1]))
    y0, y1, y2 = float(mag_db[idx - 1]), float(mag_db[idx]), float(mag_db[idx + 1])
    delta = _parabolic_interp(y0, y1, y2)
    return float(y1 - 0.25 * (y0 - y2) * delta)


def _median_smooth_f0(f0s: list[float | None]) -> list[float | None]:
    """Apply a 3-frame median filter on voiced stretches to remove octave blips."""
    out = list(f0s)
    n = len(f0s)
    for i in range(1, n - 1):
        a, b, c = f0s[i - 1], f0s[i], f0s[i + 1]
        if a is not None and b is not None and c is not None:
            out[i] = float(np.median([a, b, c]))
    return out


def extract_features(
    audio: np.ndarray,
    config: FeatureConfig | None = None,
) -> list[FrameFeatures]:
    """Extract frame-by-frame acoustic features from mono audio."""
    cfg = config or FeatureConfig()
    if audio.size < cfg.frame_size:
        padded = np.pad(audio, (0, cfg.frame_size - audio.size))
    else:
        padded = audio

    n_frames = 1 + (padded.size - cfg.frame_size) // cfg.hop_size
    window = np.hanning(cfg.frame_size).astype(np.float64)

    # Precompute window autocorrelation for Praat-style HNR
    ac_fft = 1 << (2 * cfg.frame_size - 1).bit_length()
    win_spec = np.fft.rfft(window, n=ac_fft)
    win_ac = np.fft.irfft(
        win_spec.real * win_spec.real + win_spec.imag * win_spec.imag,
        n=ac_fft,
    )
    win_ac = win_ac / (win_ac[0] + 1e-12)

    freqs = np.fft.rfftfreq(cfg.n_fft, d=1.0 / cfg.sr)
    tau_min = max(2, int(cfg.sr / cfg.f0_max))
    tau_max = min(cfg.frame_size // 2 - 2, int(cfg.sr / cfg.f0_min))

    # First pass: RMS & YIN F0 so we can compute relative silence threshold and median-smooth F0
    frames_raw: list[np.ndarray] = []
    rms_dbs: list[float] = []
    raw_f0s: list[float | None] = []
    apers: list[float] = []

    for i in range(n_frames):
        start = i * cfg.hop_size
        frame = padded[start : start + cfg.frame_size]
        frames_raw.append(frame)

        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)) + 1e-12)
        rms_db = 20.0 * math.log10(rms)
        rms_dbs.append(rms_db)

    peak_rms_db = float(np.percentile(rms_dbs, 95)) if rms_dbs else -60.0
    active_gate_db = max(cfg.silence_dbfs, peak_rms_db + cfg.relative_silence_db)

    for frame, rms_db in zip(frames_raw, rms_dbs, strict=True):
        if rms_db < active_gate_db:
            raw_f0s.append(None)
            apers.append(1.0)
        else:
            f0_hz, aper = _yin_pitch(
                frame=frame,
                sr=cfg.sr,
                tau_min=tau_min,
                tau_max=tau_max,
                threshold=cfg.yin_threshold,
                max_aperiodicity=cfg.yin_max_aperiodicity,
            )
            raw_f0s.append(f0_hz)
            apers.append(aper)

    smoothed_f0s = _median_smooth_f0(raw_f0s)

    voiced_rms = [
        r for r, f0 in zip(rms_dbs, smoothed_f0s, strict=True) if f0 is not None
    ]
    ref_rms_db = float(np.percentile(voiced_rms, 90)) if voiced_rms else peak_rms_db

    band_low = (freqs >= 70.0) & (freqs <= 4500.0)
    band_hf = (freqs >= 1500.0) & (freqs <= 4500.0)
    band_core = (freqs >= 1800.0) & (freqs <= 4500.0)
    band_noise = (freqs >= 4500.0) & (freqs <= min(10000.0, float(freqs[-1])))
    band_a3 = (freqs >= 2000.0) & (freqs <= 3800.0)

    results: list[FrameFeatures] = []
    for i, (frame, rms_db, f0_hz, aper) in enumerate(
        zip(frames_raw, rms_dbs, smoothed_f0s, apers, strict=True)
    ):
        time_s = (i * cfg.hop_size + cfg.frame_size * 0.5) / cfg.sr
        rms_rel_db = float(np.clip(rms_db - ref_rms_db, -35.0, 6.0))

        xw = (frame.astype(np.float64) - float(np.mean(frame))) * window
        mag = np.abs(np.fft.rfft(xw, n=cfg.n_fft)) + 1e-12
        power = mag * mag
        mag_db = 20.0 * np.log10(mag)

        total_power = float(np.sum(power)) + 1e-12
        low_power = float(np.sum(power[band_low])) + 1e-12
        core_power = float(np.sum(power[band_core])) + 1e-12
        noise_power = float(np.sum(power[band_noise])) + 1e-12
        hf_ratio = float(np.sum(power[band_hf]) / low_power)
        noise_hf_ratio = float(noise_power / total_power)
        edge_core_db = float(np.clip(10.0 * math.log10(core_power / noise_power), -15.0, 40.0))
        centroid = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-12))

        if f0_hz is None:
            results.append(
                FrameFeatures(
                    time_s=round(time_s, 4),
                    voiced=False,
                    rms_db=round(rms_db, 2),
                    rms_rel_db=round(rms_rel_db, 2),
                    yin_aperiodicity=round(aper, 4),
                    hf_ratio=round(hf_ratio, 4),
                    noise_hf_ratio=round(noise_hf_ratio, 4),
                    edge_core_db=round(edge_core_db, 2),
                    spectral_centroid_hz=round(centroid, 1),
                )
            )
            continue

        midi = hz_to_midi(f0_hz)
        note = midi_to_note(midi)

        h1 = _extract_harmonic_db(mag_db, freqs, f0_hz)
        h2 = _extract_harmonic_db(mag_db, freqs, 2.0 * f0_hz)
        h1_h2_db = (h1 - h2) if (h1 is not None and h2 is not None) else None

        # H1 - A3: H1 minus strongest spectral peak in 2.0-3.8 kHz brilliance band
        a3_peak = float(np.max(mag_db[band_a3])) if np.any(band_a3) else None
        h1_a3_db = (h1 - a3_peak) if (h1 is not None and a3_peak is not None) else None

        # Multi-harmonic spectral slope (dB/octave across H1..H8)
        octs: list[float] = []
        h_dbs: list[float] = []
        for k in range(1, 9):
            hk = _extract_harmonic_db(mag_db, freqs, k * f0_hz)
            if hk is not None:
                octs.append(math.log2(k))
                h_dbs.append(hk)
        if len(octs) >= 3:
            ox = np.array(octs, dtype=np.float64)
            oy = np.array(h_dbs, dtype=np.float64)
            ox_c = ox - float(np.mean(ox))
            slope = float(np.dot(ox_c, oy - float(np.mean(oy))) / (np.dot(ox_c, ox_c) + 1e-12))
        else:
            slope = None

        hnr_db = _compute_hnr_db(
            frame=frame,
            window=window,
            win_ac=win_ac,
            sr=cfg.sr,
            f0_hz=f0_hz,
            fft_size=ac_fft,
        )
        cpp_db = _compute_cpp_db(
            mag_db=mag_db,
            n_fft=cfg.n_fft,
            q_min=tau_min,
            q_max=min(tau_max, cfg.n_fft // 2 - 2),
        )

        results.append(
            FrameFeatures(
                time_s=round(time_s, 4),
                voiced=True,
                rms_db=round(rms_db, 2),
                rms_rel_db=round(rms_rel_db, 2),
                f0_hz=round(f0_hz, 2),
                midi=round(midi, 2),
                note=note,
                yin_aperiodicity=round(aper, 4),
                h1_h2_db=round(h1_h2_db, 2) if h1_h2_db is not None else None,
                h1_a3_db=round(h1_a3_db, 2) if h1_a3_db is not None else None,
                spectral_slope_db_oct=round(slope, 2) if slope is not None else None,
                hnr_db=round(hnr_db, 2),
                cpp_db=round(cpp_db, 2),
                hf_ratio=round(hf_ratio, 4),
                noise_hf_ratio=round(noise_hf_ratio, 4),
                edge_core_db=round(edge_core_db, 2),
                spectral_centroid_hz=round(centroid, 1),
            )
        )

    return results
