"""Audio denoising and studio noise gate with Attack/Hold/Release envelope filtering.

Implemented with pure NumPy/SciPy operations and control-rate gate state machine
so the exact DSP stages (HPF -> STFT Wiener denoise -> Hysteresis A/H/R Gate)
translate cleanly to C++ / JUCE VST later.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal


@dataclass(slots=True)
class DenoiseConfig:
    """User-tunable preprocessing denoise and noise-gate settings."""

    enabled: bool = True
    highpass_hz: float = 75.0  # Sub-vocal rumble filter (0 disables)
    denoise_strength: float = 0.45  # 0.0 = off, 1.0 = aggressive stationary noise removal
    spectral_floor_db: float = -22.0  # Minimum STFT gain floor to avoid musical-noise artifacts
    gate_enabled: bool = True
    gate_threshold_db: float = -40.0  # dBFS level to open the gate
    gate_hysteresis_db: float = 4.0  # Close threshold = threshold - hysteresis
    gate_attack_ms: float = 8.0  # Gate opening ramp time (ms)
    gate_hold_ms: float = 60.0  # Minimum stay-open time after dropping below close threshold (ms)
    gate_release_ms: float = 120.0  # Gate closing decay time (ms)
    gate_range_db: float = -45.0  # Max attenuation when gate is closed (dB)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class DenoiseStats:
    """Diagnostic summary of how preprocessing affected the clip."""

    enabled: bool
    noise_floor_before_db: float
    noise_floor_after_db: float
    noise_reduction_db: float
    gate_closed_pct: float
    peak_before_db: float
    peak_after_db: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class DenoiseOutput:
    """Processed audio alongside diagnostics and downsampled gate gain envelope."""

    audio: np.ndarray
    gate_envelope: list[float]  # 0.0..1.0 downsampled gain curve for UI overlay
    stats: DenoiseStats


def _estimate_noise_floor_db(audio: np.ndarray, sr: int) -> float:
    """Estimate clip noise floor (dBFS) from the 10th percentile of 20 ms frame RMS."""
    if audio.size == 0:
        return -90.0
    hop = max(1, int(round(0.02 * sr)))
    n_blocks = max(1, audio.size // hop)
    trimmed = audio[: n_blocks * hop].reshape(n_blocks, hop)
    rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1) + 1e-12)
    p10 = float(np.percentile(rms, 10))
    return round(float(np.clip(20.0 * math.log10(max(p10, 1e-6)), -96.0, 0.0)), 1)


def _peak_db(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -96.0
    pk = float(np.max(np.abs(audio)))
    return round(float(np.clip(20.0 * math.log10(max(pk, 1e-6)), -96.0, 0.0)), 1)


def apply_highpass(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth high-pass filter to remove mic rumble."""
    if cutoff_hz <= 0.0 or cutoff_hz >= sr * 0.45 or audio.size < 16:
        return audio.astype(np.float32, copy=True)
    sos = signal.butter(2, cutoff_hz, btype="highpass", fs=sr, output="sos")
    filtered = signal.sosfiltfilt(sos, audio.astype(np.float64))
    return filtered.astype(np.float32)


def apply_spectral_denoise(
    audio: np.ndarray,
    sr: int,
    strength: float,
    spectral_floor_db: float = -22.0,
) -> np.ndarray:
    """Stationary noise reduction via STFT Wiener filtering with gain smoothing."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0.0 or audio.size < 512:
        return audio.astype(np.float32, copy=True)

    nperseg = min(1024, audio.size)
    noverlap = (nperseg * 3) // 4
    _, _, zxx = signal.stft(
        audio.astype(np.float64),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
    )
    power = (zxx.real * zxx.real) + (zxx.imag * zxx.imag) + 1e-12
    n_frames = power.shape[1]
    if n_frames < 4:
        return audio.astype(np.float32, copy=True)

    # Estimate stationary noise PSD from the quietest 12% of STFT frames (mean matches
    # the true expected power of exponentially distributed noise bins).
    frame_energy = np.sum(power, axis=0)
    k_quiet = max(2, int(math.ceil(n_frames * 0.12)))
    quiet_idx = np.argpartition(frame_energy, k_quiet - 1)[:k_quiet]
    noise_psd = np.mean(power[:, quiet_idx], axis=1, keepdims=True)

    # Oversubtraction & exponential dB floor scale smoothly with user strength
    alpha = 0.8 + 2.6 * strength
    max_floor_db = float(np.clip(spectral_floor_db, -48.0, -6.0))
    effective_floor_db = max(max_floor_db, -4.0 + strength * (max_floor_db + 4.0))
    effective_floor = 10.0 ** (effective_floor_db / 20.0)

    clean_power = np.maximum(power - alpha * noise_psd, 0.0)
    wiener_gain = np.sqrt(clean_power / (clean_power + (0.4 + 1.2 * strength) * noise_psd + 1e-12))
    gain = np.maximum(wiener_gain, effective_floor)

    # Light temporal & frequency smoothing on gain mask prevents musical-noise chirping
    if n_frames >= 3:
        gain[:, 1:-1] = 0.2 * gain[:, :-2] + 0.6 * gain[:, 1:-1] + 0.2 * gain[:, 2:]
    if gain.shape[0] >= 3:
        gain[1:-1, :] = 0.2 * gain[:-2, :] + 0.6 * gain[1:-1, :] + 0.2 * gain[2:, :]

    _, denoised = signal.istft(
        zxx * gain,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
    )
    out = denoised[: audio.size]
    if out.size < audio.size:
        out = np.pad(out, (0, audio.size - out.size))
    return out.astype(np.float32)


def apply_noise_gate(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -40.0,
    hysteresis_db: float = 4.0,
    attack_ms: float = 8.0,
    hold_ms: float = 60.0,
    release_ms: float = 120.0,
    range_db: float = -45.0,
    envelope_bins: int = 400,
) -> tuple[np.ndarray, list[float], float]:
    """Apply a hysteresis Noise Gate with Attack/Hold/Release envelope filtering.

    Runs the sidechain level detector and A/H/R state machine at 500 Hz (2 ms)
    control rate and linearly interpolates the gain curve back to audio rate for
    click-free gating and <25 ms execution even on multi-minute tracks.
    """
    n = audio.size
    if n == 0:
        return audio.astype(np.float32, copy=True), [], 0.0

    # Control-rate block size (~2 ms -> 500 Hz control rate)
    block = max(1, int(round(sr * 0.002)))
    ctrl_dt_ms = 1000.0 * block / sr
    n_blocks = int(math.ceil(n / block))
    pad_len = n_blocks * block - n
    padded = np.pad(audio.astype(np.float64), (0, pad_len)) if pad_len > 0 else audio.astype(
        np.float64
    )
    blocks = padded.reshape(n_blocks, block)

    # Sidechain RMS per 2 ms block + fast level follower (5 ms attack / 20 ms release)
    block_rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
    det_att = 1.0 - math.exp(-ctrl_dt_ms / 5.0)
    det_rel = 1.0 - math.exp(-ctrl_dt_ms / 20.0)

    open_thresh = 10.0 ** (threshold_db / 20.0)
    close_thresh = 10.0 ** ((threshold_db - max(0.0, hysteresis_db)) / 20.0)
    floor_gain = 10.0 ** (float(np.clip(range_db, -96.0, 0.0)) / 20.0)

    # Gate Attack / Release smoothing coefficients (time constant reaches ~90% within param ms)
    att_coeff = 1.0 - math.exp(-2.3 * ctrl_dt_ms / max(attack_ms, 0.5))
    rel_coeff = 1.0 - math.exp(-2.3 * ctrl_dt_ms / max(release_ms, 1.0))
    hold_blocks = int(round(max(0.0, hold_ms) / ctrl_dt_ms))

    ctrl_gain = np.empty(n_blocks, dtype=np.float64)
    env = 0.0
    gate_open = False
    hold_left = 0
    gain = floor_gain
    closed_count = 0

    for i in range(n_blocks):
        lvl = float(block_rms[i])
        if lvl > env:
            env += det_att * (lvl - env)
        else:
            env += det_rel * (lvl - env)

        if gate_open:
            if env >= close_thresh:
                hold_left = hold_blocks
            elif hold_left > 0:
                hold_left -= 1
            else:
                gate_open = False
        else:
            if env >= open_thresh:
                gate_open = True
                hold_left = hold_blocks

        target = 1.0 if gate_open else floor_gain
        if target > gain:
            gain += att_coeff * (target - gain)
        else:
            gain += rel_coeff * (target - gain)

        ctrl_gain[i] = gain
        if not gate_open:
            closed_count += 1

    # Linearly interpolate control-rate gain to full audio sample rate
    ctrl_x = np.arange(n_blocks, dtype=np.float64) * block + 0.5 * block
    sample_x = np.arange(n, dtype=np.float64)
    sample_gain = np.interp(sample_x, ctrl_x, ctrl_gain)
    gated = (audio.astype(np.float64) * sample_gain).astype(np.float32)

    # Downsample gate envelope to align with waveform_peaks in the Web UI
    bins = min(envelope_bins, n_blocks)
    env_chunks = np.array_split(ctrl_gain, bins)
    gate_env = [round(float(np.mean(c)), 4) for c in env_chunks]
    closed_pct = round(100.0 * closed_count / max(1, n_blocks), 1)
    return gated, gate_env, closed_pct


def preprocess_audio(
    audio: np.ndarray,
    sr: int,
    config: DenoiseConfig | None = None,
) -> DenoiseOutput:
    """Run HPF -> STFT spectral denoise -> Hysteresis Attack/Hold/Release noise gate."""
    cfg = config or DenoiseConfig()
    noise_before = _estimate_noise_floor_db(audio, sr)
    peak_before = _peak_db(audio)

    if not cfg.enabled:
        return DenoiseOutput(
            audio=audio.astype(np.float32, copy=True),
            gate_envelope=[1.0] * min(400, max(1, audio.size)),
            stats=DenoiseStats(
                enabled=False,
                noise_floor_before_db=noise_before,
                noise_floor_after_db=noise_before,
                noise_reduction_db=0.0,
                gate_closed_pct=0.0,
                peak_before_db=peak_before,
                peak_after_db=peak_before,
            ),
        )

    processed = apply_highpass(audio, sr, cfg.highpass_hz)
    processed = apply_spectral_denoise(
        processed,
        sr,
        strength=cfg.denoise_strength,
        spectral_floor_db=cfg.spectral_floor_db,
    )

    if cfg.gate_enabled:
        processed, gate_env, closed_pct = apply_noise_gate(
            processed,
            sr,
            threshold_db=cfg.gate_threshold_db,
            hysteresis_db=cfg.gate_hysteresis_db,
            attack_ms=cfg.gate_attack_ms,
            hold_ms=cfg.gate_hold_ms,
            release_ms=cfg.gate_release_ms,
            range_db=cfg.gate_range_db,
        )
    else:
        gate_env = [1.0] * min(400, max(1, audio.size))
        closed_pct = 0.0

    noise_after = _estimate_noise_floor_db(processed, sr)
    peak_after = _peak_db(processed)
    reduction = round(max(0.0, noise_before - noise_after), 1)

    return DenoiseOutput(
        audio=processed,
        gate_envelope=gate_env,
        stats=DenoiseStats(
            enabled=True,
            noise_floor_before_db=noise_before,
            noise_floor_after_db=noise_after,
            noise_reduction_db=reduction,
            gate_closed_pct=closed_pct,
            peak_before_db=peak_before,
            peak_after_db=peak_after,
        ),
    )
