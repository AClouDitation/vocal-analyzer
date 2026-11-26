"""Audio loading, WAV encoding, and synthetic vocal demo generation."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

TARGET_SR = 22050


def load_audio_native(
    source: Path | str | bytes,
) -> tuple[np.ndarray, int]:
    """Load an audio file or raw bytes at native sample rate, preserving channels (N, C)."""
    if isinstance(source, bytes):
        data, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
    else:
        data, sr = sf.read(Path(source), dtype="float32", always_2d=True)

    if data.size == 0:
        raise ValueError("Audio file contains no samples.")
    return data.astype(np.float32, copy=False), int(sr)


def to_mono_resampled(
    data: np.ndarray,
    sr: int,
    target_sr: int = TARGET_SR,
) -> tuple[np.ndarray, int]:
    """Downmix (N,) or (N, C) float audio to DC-removed mono float32 at ``target_sr``."""
    arr = np.asarray(data, dtype=np.float32)
    mono = np.mean(arr, axis=1, dtype=np.float32) if arr.ndim == 2 else arr.astype(np.float32)
    if mono.size == 0:
        raise ValueError("Audio file contains no samples.")

    mono = mono - float(np.mean(mono))

    if sr != target_sr:
        gcd = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(sr) // gcd
        mono = signal.resample_poly(mono, up, down).astype(np.float32)

    return mono, target_sr


def load_audio(
    source: Path | str | bytes,
    target_sr: int = TARGET_SR,
) -> tuple[np.ndarray, int]:
    """Load an audio file or raw audio bytes into mono float32 at ``target_sr``."""
    data, sr = load_audio_native(source)
    return to_mono_resampled(data, sr=sr, target_sr=target_sr)


def audio_to_wav_bytes(audio: np.ndarray, sr: int = TARGET_SR) -> bytes:
    """Encode mono float audio into PCM_16 WAV bytes."""
    clipped = np.clip(audio, -1.0, 1.0).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, clipped, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _synth_voiced_segment(
    sr: int,
    duration_s: float,
    f0_start: float,
    f0_end: float,
    rolloff_power: float,
    h2_boost_db: float,
    singer_formant_db: float,
    noise_level: float,
    amplitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize a stylized vowel-like vocal note with controlled tilt and breathiness."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr

    # Smooth pitch glide with subtle natural vibrato
    f0_curve = np.linspace(f0_start, f0_end, n)
    vibrato = 1.0 + 0.008 * np.sin(2.0 * np.pi * 5.4 * t)
    inst_f0 = f0_curve * vibrato
    phase = 2.0 * np.pi * np.cumsum(inst_f0) / sr

    nyquist = sr * 0.48
    max_harmonics = min(24, int(nyquist / max(f0_start, f0_end)))
    y = np.zeros(n, dtype=np.float64)

    for k in range(1, max_harmonics + 1):
        hk_freq = 0.5 * (f0_start + f0_end) * k
        if hk_freq >= nyquist:
            break
        gain = 1.0 / (k**rolloff_power)
        if k == 2:
            gain *= 10.0 ** (h2_boost_db / 20.0)
        # Mild vowel formant shaping around F1=650 Hz and singer's formant around 2800 Hz
        f1_shape = 1.0 + 0.6 * math.exp(-0.5 * ((hk_freq - 650.0) / 220.0) ** 2)
        sf_gain = 10.0 ** (singer_formant_db / 20.0)
        sf_shape = 1.0 + (sf_gain - 1.0) * math.exp(-0.5 * ((hk_freq - 2800.0) / 480.0) ** 2)
        y += gain * f1_shape * sf_shape * np.sin(k * phase)

    # Normalize harmonic core before adding aspiration noise
    rms = float(np.sqrt(np.mean(y * y)) + 1e-12)
    y = y / rms

    if noise_level > 0.0:
        white = rng.standard_normal(n)
        sos = signal.butter(
            3,
            [1200.0, min(8500.0, nyquist)],
            btype="bandpass",
            fs=sr,
            output="sos",
        )
        breath = signal.sosfilt(sos, white)
        breath = breath / (float(np.sqrt(np.mean(breath * breath))) + 1e-12)
        y = y + noise_level * breath

    # Smooth attack/release envelope
    fade = min(int(0.06 * sr), n // 4)
    env = np.ones(n, dtype=np.float64)
    if fade > 0:
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)

    y = y * env
    peak = float(np.max(np.abs(y)) + 1e-12)
    return (amplitude * y / peak).astype(np.float32)


def generate_demo_vocal(sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Generate a 6-register synthetic vocal phrase for UI testing and DSP debugging."""
    rng = np.random.default_rng(42)
    pause = np.zeros(int(0.16 * sr), dtype=np.float32)

    segments = [
        # 1. Chest Voice (D3 -> E3): thick fold contact, strong H2 & upper harmonics
        _synth_voiced_segment(
            sr=sr,
            duration_s=1.35,
            f0_start=146.8,
            f0_end=164.8,
            rolloff_power=0.85,
            h2_boost_db=4.5,
            singer_formant_db=6.0,
            noise_level=0.02,
            amplitude=0.82,
            rng=rng,
        ),
        # 2. Strong Mix (F#4): high energy & closure above P1
        _synth_voiced_segment(
            sr=sr,
            duration_s=1.35,
            f0_start=369.99,
            f0_end=372.0,
            rolloff_power=0.95,
            h2_boost_db=3.5,
            singer_formant_db=8.5,
            noise_level=0.03,
            amplitude=0.90,
            rng=rng,
        ),
        # 3. Balanced Mix (G4): moderate spectral tilt & clean closure
        _synth_voiced_segment(
            sr=sr,
            duration_s=1.35,
            f0_start=392.0,
            f0_end=392.0,
            rolloff_power=1.65,
            h2_boost_db=-1.0,
            singer_formant_db=2.5,
            noise_level=0.04,
            amplitude=0.72,
            rng=rng,
        ),
        # 4. Light Mix (G#4): thinner harmonic spectrum, gentle connected airflow
        _synth_voiced_segment(
            sr=sr,
            duration_s=1.35,
            f0_start=415.3,
            f0_end=415.3,
            rolloff_power=2.35,
            h2_boost_db=-3.0,
            singer_formant_db=0.0,
            noise_level=0.10,
            amplitude=0.56,
            rng=rng,
        ),
        # 5. Head Voice (C5): high M2, light weight, clean & resonant (high HNR)
        _synth_voiced_segment(
            sr=sr,
            duration_s=1.35,
            f0_start=523.25,
            f0_end=523.25,
            rolloff_power=2.45,
            h2_boost_db=-4.0,
            singer_formant_db=1.5,
            noise_level=0.02,
            amplitude=0.64,
            rng=rng,
        ),
        # 6. Falsetto (B4): very steep roll-off + clear breathy aspiration noise
        _synth_voiced_segment(
            sr=sr,
            duration_s=1.35,
            f0_start=493.88,
            f0_end=493.88,
            rolloff_power=3.3,
            h2_boost_db=-6.0,
            singer_formant_db=-4.0,
            noise_level=0.52,
            amplitude=0.48,
            rng=rng,
        ),
    ]

    chunks: list[np.ndarray] = [pause]
    for seg in segments:
        chunks.append(seg)
        chunks.append(pause)
    return np.concatenate(chunks), sr
