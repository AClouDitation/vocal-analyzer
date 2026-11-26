"""Tests for acoustic DSP extraction and 6-register vocal classification."""

from __future__ import annotations

import numpy as np

from vocal_analyzer.audio import TARGET_SR, generate_demo_vocal
from vocal_analyzer.classifier import ClassifierParams
from vocal_analyzer.features import extract_features
from vocal_analyzer.pipeline import analyze_samples, reclassify_analysis


def _make_harmonic_tone(
    f0_hz: float,
    duration_s: float = 0.6,
    rolloff: float = 1.0,
    noise_amp: float = 0.0,
    sr: int = TARGET_SR,
) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float64) / sr
    y = np.zeros_like(t)
    for k in range(1, 12):
        if k * f0_hz < sr * 0.45:
            y += (1.0 / (k**rolloff)) * np.sin(2.0 * np.pi * k * f0_hz * t)
    y = y / (np.sqrt(np.mean(y * y)) + 1e-12)
    if noise_amp > 0:
        rng = np.random.default_rng(7)
        y = y + noise_amp * rng.standard_normal(y.size)
    y = 0.6 * y / (np.max(np.abs(y)) + 1e-12)
    return y.astype(np.float32)


def test_yin_pitch_and_acoustic_feature_trends() -> None:
    clean_thick = _make_harmonic_tone(220.0, rolloff=0.7, noise_amp=0.0)
    breathy_thin = _make_harmonic_tone(440.0, rolloff=3.2, noise_amp=0.45)

    feats_thick = [f for f in extract_features(clean_thick) if f.voiced]
    feats_breathy = [f for f in extract_features(breathy_thin) if f.voiced]

    assert len(feats_thick) > 10
    assert len(feats_breathy) > 10

    f0_thick = float(np.median([f.f0_hz for f in feats_thick if f.f0_hz is not None]))
    f0_breathy = float(np.median([f.f0_hz for f in feats_breathy if f.f0_hz is not None]))
    assert abs(f0_thick - 220.0) < 3.0
    assert abs(f0_breathy - 440.0) < 6.0

    # Thick tone should have lower H1-H2 and higher HNR & CPP than breathy thin tone
    h1h2_thick = float(np.median([f.h1_h2_db for f in feats_thick if f.h1_h2_db is not None]))
    h1h2_breathy = float(np.median([f.h1_h2_db for f in feats_breathy if f.h1_h2_db is not None]))
    assert h1h2_thick < h1h2_breathy

    hnr_thick = float(np.median([f.hnr_db for f in feats_thick if f.hnr_db is not None]))
    hnr_breathy = float(np.median([f.hnr_db for f in feats_breathy if f.hnr_db is not None]))
    assert hnr_thick > hnr_breathy + 4.0

    cpp_thick = float(np.median([f.cpp_db for f in feats_thick if f.cpp_db is not None]))
    cpp_breathy = float(np.median([f.cpp_db for f in feats_breathy if f.cpp_db is not None]))
    assert cpp_thick > cpp_breathy


def test_yin_avoids_octave_up_on_strong_twang_high_harmonic() -> None:
    """Strong H4 twang (+18 dB over H1) must still lock onto true F0 (A#4), not A#5/D#5."""
    sr = TARGET_SR
    f0_true = 466.16  # A#4
    t = np.arange(int(sr * 0.6), dtype=np.float64) / sr
    # Match real twang spectrum: H1 weak, H4 (1865 Hz) +18 dB louder than H1
    amps = {1: 1.0, 2: 1.2, 3: 1.8, 4: 8.0, 5: 1.4, 6: 0.9}
    y = np.zeros_like(t)
    for k, amp in amps.items():
        y += amp * np.sin(2.0 * np.pi * k * f0_true * t + 0.3 * k)
    y = (0.5 * y / (np.max(np.abs(y)) + 1e-12)).astype(np.float32)

    feats = [f for f in extract_features(y) if f.voiced and f.f0_hz is not None]
    assert len(feats) > 10
    med_f0 = float(np.median([f.f0_hz for f in feats if f.f0_hz is not None]))
    assert abs(med_f0 - f0_true) < 4.0, f"Expected ~{f0_true:.1f} Hz (A#4), got {med_f0:.1f} Hz"
    # Ensure no frame jumped to A#5 (~932 Hz) or D#5 (~622 Hz)
    assert all(f.f0_hz is not None and f.f0_hz < 520.0 for f in feats)


def test_demo_vocal_detects_all_six_registers() -> None:
    audio, sr = generate_demo_vocal(sr=TARGET_SR)
    result = analyze_samples(audio, sr=sr)

    detected = {seg.register for seg in result.segments}
    expected = {"chest", "strong_mix", "balanced_mix", "light_mix", "head", "falsetto"}
    assert detected == expected, f"Expected all 6 registers, got {detected} ({result.segments})"
    assert len(result.waveform_peaks) > 100
    assert abs(sum(result.distribution_pct.values()) - 100.0) < 1.0

    # Verify edge-vibration scale ordering:
    # Head & Light Mix > Balanced Mix > Chest, and clean Head > breathy Falsetto
    by_reg = {seg.register: seg for seg in result.segments}
    assert by_reg["head"].avg_edge_degree > by_reg["balanced_mix"].avg_edge_degree
    assert by_reg["light_mix"].avg_edge_degree > by_reg["chest"].avg_edge_degree
    assert by_reg["head"].avg_edge_degree > by_reg["falsetto"].avg_edge_degree + 0.35
    assert by_reg["falsetto"].edge_level == "AIRY"
    assert by_reg["chest"].edge_level == "L1"

    # Verify physiology scales:
    # Strong Mix (strong 2.8 kHz singer's formant + heavy high closure) has higher
    # Twang and Tension than soft breathy Falsetto.
    assert by_reg["strong_mix"].avg_twang_degree > by_reg["falsetto"].avg_twang_degree + 0.25
    assert by_reg["strong_mix"].avg_tension_degree > by_reg["falsetto"].avg_tension_degree + 0.30
    assert -1.0 <= by_reg["strong_mix"].avg_larynx_height <= 1.0


def test_larynx_height_responds_to_formant_shift_and_baseline() -> None:
    audio, sr = generate_demo_vocal(sr=TARGET_SR)
    base = analyze_samples(audio, sr=sr, params=ClassifierParams(larynx_neutral_f3_hz=2600.0))
    # Raising the neutral F3 reference baseline shifts perceived larynx height downward
    low_shifted = reclassify_analysis(base, ClassifierParams(larynx_neutral_f3_hz=3200.0))

    base_larynx = float(
        np.mean([p.larynx_height for p in base.predictions if p.larynx_height is not None])
    )
    shifted_larynx = float(
        np.mean([p.larynx_height for p in low_shifted.predictions if p.larynx_height is not None])
    )
    assert shifted_larynx < base_larynx - 0.15


def test_reclassify_updates_predictions_without_reextracting_dsp() -> None:
    audio, sr = generate_demo_vocal(sr=TARGET_SR)
    base = analyze_samples(audio, sr=sr)

    # Pushing weight_bias up strongly should increase chest/strong_mix share
    heavy_params = ClassifierParams(weight_bias=0.30)
    heavy = reclassify_analysis(base, heavy_params)

    assert heavy.frames is base.frames
    base_heavy = base.distribution_pct["chest"] + base.distribution_pct["strong_mix"]
    new_heavy = heavy.distribution_pct["chest"] + heavy.distribution_pct["strong_mix"]
    assert new_heavy > base_heavy
