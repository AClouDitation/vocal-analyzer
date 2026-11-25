"""Tests for automatic personal passaggio (P1/P2) and F3 calibration."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from vocal_analyzer.audio import TARGET_SR, generate_demo_vocal
from vocal_analyzer.calibration import estimate_vocal_calibration
from vocal_analyzer.features import FrameFeatures
from vocal_analyzer.pipeline import analyze_samples
from vocal_analyzer.web.app import create_app


def _make_synthetic_frames(
    low_midi: float,
    p1_true: float,
    p2_true: float,
    f3_hz: float,
    n_frames: int = 180,
) -> list[FrameFeatures]:
    """Generate realistic synthetic FrameFeatures sweeping from chest through mix to head."""
    midis = np.linspace(low_midi, p2_true + 4.0, n_frames)
    frames: list[FrameFeatures] = []
    for i, midi in enumerate(midis):
        f0 = float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))
        # Smooth vocal thinning across [p1_true, p2_true]
        t = float(np.clip((midi - p1_true) / max(p2_true - p1_true, 1.0), 0.0, 1.0))
        h1_h2 = -1.0 + 18.0 * t
        h1_a3 = 12.0 + 26.0 * t
        slope = -5.0 - 12.0 * t
        frames.append(
            FrameFeatures(
                time_s=round(i * 0.02, 4),
                voiced=True,
                rms_db=-14.0 - 4.0 * t,
                rms_rel_db=-2.0 - 4.0 * t,
                f0_hz=round(f0, 2),
                midi=round(float(midi), 2),
                note=None,
                yin_aperiodicity=0.02,
                h1_h2_db=round(h1_h2, 2),
                h1_a3_db=round(h1_a3, 2),
                spectral_slope_db_oct=round(slope, 2),
                hnr_db=22.0,
                cpp_db=16.0,
                hf_ratio=0.3,
                noise_hf_ratio=0.01,
                edge_core_db=16.0,
                twang_ratio_db=-10.0,
                twang_prominence_db=10.0,
                larynx_bright_db=-4.0,
                f1_hz=550.0,
                f2_hz=1450.0,
                f3_hz=f3_hz,
                spectral_centroid_hz=1200.0,
            )
        )
    return frames


def test_calibration_separates_baritone_and_soprano() -> None:
    baritone_frames = _make_synthetic_frames(
        low_midi=45.0,  # A2
        p1_true=60.0,  # C4
        p2_true=65.0,  # F4
        f3_hz=2450.0,
    )
    soprano_frames = _make_synthetic_frames(
        low_midi=59.0,  # B3
        p1_true=71.0,  # B4
        p2_true=76.0,  # E5
        f3_hz=3050.0,
    )

    cal_bari = estimate_vocal_calibration(baritone_frames)
    cal_sop = estimate_vocal_calibration(soprano_frames)

    assert cal_bari.method == "transition"
    assert cal_sop.method == "transition"
    assert cal_bari.confidence >= 0.7
    assert cal_sop.confidence >= 0.7

    # Within ~2 semitones of true passaggi and clearly separated by voice type
    assert abs(cal_bari.passaggio_1_midi - 60.0) <= 2.5
    assert abs(cal_sop.passaggio_1_midi - 71.0) <= 2.5
    assert cal_sop.passaggio_1_midi > cal_bari.passaggio_1_midi + 7.0
    assert cal_sop.larynx_neutral_f3_hz > cal_bari.larynx_neutral_f3_hz + 400.0


def test_male_pop_belting_song_does_not_overestimate_p1_to_a4() -> None:
    """Male singing verses E3-E4, heavy belt up to G4/A4, thin mix only at G4-C5."""
    frames: list[FrameFeatures] = []
    verse_midis = np.concatenate(
        [
            np.linspace(52.0, 62.0, 90),  # E3 - D4
            np.linspace(55.0, 67.0, 60),  # G3 - G4 heavy belt
        ]
    )
    for i, midi in enumerate(verse_midis):
        f0 = float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))
        frames.append(
            FrameFeatures(
                time_s=round(i * 0.02, 4),
                voiced=True,
                rms_db=-14.0,
                rms_rel_db=-2.0,
                f0_hz=round(f0, 2),
                midi=round(float(midi), 2),
                yin_aperiodicity=0.02,
                h1_h2_db=0.5,
                h1_a3_db=14.0,
                spectral_slope_db_oct=-6.0,
                hnr_db=22.0,
                cpp_db=16.0,
                f1_hz=550.0,
                f2_hz=1450.0,
                f3_hz=2650.0,
            )
        )
    for j, midi in enumerate(np.linspace(67.0, 72.0, 30)):
        f0 = float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))
        frames.append(
            FrameFeatures(
                time_s=round((len(verse_midis) + j) * 0.02, 4),
                voiced=True,
                rms_db=-18.0,
                rms_rel_db=-6.0,
                f0_hz=round(f0, 2),
                midi=round(float(midi), 2),
                yin_aperiodicity=0.03,
                h1_h2_db=14.0,
                h1_a3_db=34.0,
                spectral_slope_db_oct=-15.0,
                hnr_db=21.0,
                cpp_db=14.0,
                f1_hz=600.0,
                f2_hz=1550.0,
                f3_hz=2700.0,
            )
        )

    cal = estimate_vocal_calibration(frames)
    # Must land in male tenor/baritenor zone (~D4-F4), never female A4 (69)
    assert 61.0 <= cal.passaggio_1_midi <= 66.0, f"Unexpected P1={cal.passaggio_1_midi}"
    assert 66.0 <= cal.passaggio_2_midi <= 71.5, f"Unexpected P2={cal.passaggio_2_midi}"


def test_narrow_range_clip_uses_tessitura_formant_prior() -> None:
    narrow = _make_synthetic_frames(
        low_midi=50.0,
        p1_true=64.0,
        p2_true=69.0,
        f3_hz=2600.0,
        n_frames=60,
    )[:20]  # Only ~3 semitones in low chest
    cal = estimate_vocal_calibration(narrow)

    assert cal.method == "tessitura_formant"
    assert cal.confidence < 0.6
    assert 58.0 <= cal.passaggio_1_midi <= 67.0
    assert 4.0 <= (cal.passaggio_2_midi - cal.passaggio_1_midi) <= 6.5


def test_demo_vocal_auto_calibrate_detects_all_six_registers() -> None:
    audio, sr = generate_demo_vocal(sr=TARGET_SR)
    result = analyze_samples(audio, sr=sr, auto_calibrate=True)

    assert result.calibration is not None
    assert result.calibration.method == "transition"
    assert result.calibration.confidence >= 0.6
    assert result.params.passaggio_1_midi == result.calibration.passaggio_1_midi
    detected = {seg.register for seg in result.segments}
    assert detected == {"chest", "strong_mix", "balanced_mix", "light_mix", "head", "falsetto"}


def test_web_demo_returns_calibration_payload() -> None:
    client = TestClient(create_app())
    res = client.post("/api/demo?auto_calibrate=true")
    assert res.status_code == 200
    analysis = res.json()["analysis"]
    assert analysis["calibration"] is not None
    assert analysis["calibration"]["passaggio_1_midi"] == analysis["params"]["passaggio_1_midi"]
    assert analysis["calibration"]["passaggio_2_midi"] == analysis["params"]["passaggio_2_midi"]
