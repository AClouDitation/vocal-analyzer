"""Tests for HPF, spectral denoise, hysteresis A/H/R noise gate, and API integration."""

from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient

from vocal_analyzer.audio import TARGET_SR, audio_to_wav_bytes, generate_demo_vocal
from vocal_analyzer.denoise import (
    DenoiseConfig,
    apply_highpass,
    apply_noise_gate,
    apply_spectral_denoise,
    preprocess_audio,
)
from vocal_analyzer.web.app import create_app


def test_highpass_attenuates_low_rumble_and_preserves_voice() -> None:
    sr = TARGET_SR
    t = np.arange(sr, dtype=np.float64) / sr
    rumble = (0.5 * np.sin(2.0 * np.pi * 35.0 * t)).astype(np.float32)
    voice = (0.5 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    rumble_out = apply_highpass(rumble, sr, cutoff_hz=85.0)
    voice_out = apply_highpass(voice, sr, cutoff_hz=85.0)

    rms_rumble_in = float(np.sqrt(np.mean(rumble**2)))
    rms_rumble_out = float(np.sqrt(np.mean(rumble_out**2)))
    rms_voice_in = float(np.sqrt(np.mean(voice**2)))
    rms_voice_out = float(np.sqrt(np.mean(voice_out**2)))

    assert rms_rumble_out < rms_rumble_in * 0.20
    assert rms_voice_out > rms_voice_in * 0.92


def test_spectral_denoise_reduces_stationary_noise_floor() -> None:
    sr = TARGET_SR
    rng = np.random.default_rng(123)
    noise = (0.04 * rng.standard_normal(sr * 2)).astype(np.float32)
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (0.5 * np.sin(2.0 * np.pi * 260.0 * t)).astype(np.float32)

    # First second: noise only; second second: tone + noise
    clip = noise.copy()
    clip[sr:] += tone

    cleaned = apply_spectral_denoise(clip, sr, strength=0.75)

    noise_rms_before = float(np.sqrt(np.mean(clip[:sr] ** 2)))
    noise_rms_after = float(np.sqrt(np.mean(cleaned[:sr] ** 2)))
    sig_rms_before = float(np.sqrt(np.mean(clip[sr:] ** 2)))
    sig_rms_after = float(np.sqrt(np.mean(cleaned[sr:] ** 2)))

    assert noise_rms_after < noise_rms_before * 0.45
    assert sig_rms_after > sig_rms_before * 0.70


def test_noise_gate_attack_hold_release_envelope_behavior() -> None:
    sr = TARGET_SR
    # 0.3s quiet noise (-50 dB) -> 0.4s loud tone (-6 dB) -> 0.6s quiet noise (-50 dB)
    rng = np.random.default_rng(7)
    n1, n2, n3 = int(0.3 * sr), int(0.4 * sr), int(0.6 * sr)
    quiet1 = (0.003 * rng.standard_normal(n1)).astype(np.float32)
    t2 = np.arange(n2, dtype=np.float64) / sr
    loud = (0.5 * np.sin(2.0 * np.pi * 330.0 * t2)).astype(np.float32)
    quiet3 = (0.003 * rng.standard_normal(n3)).astype(np.float32)
    clip = np.concatenate([quiet1, loud, quiet3])

    fast_gated, env_fast, closed_fast = apply_noise_gate(
        clip,
        sr,
        threshold_db=-32.0,
        hysteresis_db=4.0,
        attack_ms=4.0,
        hold_ms=10.0,
        release_ms=25.0,
        range_db=-45.0,
    )
    slow_gated, env_slow, closed_slow = apply_noise_gate(
        clip,
        sr,
        threshold_db=-32.0,
        hysteresis_db=4.0,
        attack_ms=60.0,
        hold_ms=80.0,
        release_ms=250.0,
        range_db=-45.0,
    )

    assert len(env_fast) > 50 and len(env_slow) > 50
    assert closed_fast > 40.0
    # Pre-onset quiet region is heavily attenuated
    assert float(np.sqrt(np.mean(fast_gated[: int(0.25 * sr)] ** 2))) < 0.0005
    # Slower attack lets less energy through in the first 25 ms of the loud burst
    onset_slice = slice(n1, n1 + int(0.025 * sr))
    assert float(np.sqrt(np.mean(slow_gated[onset_slice] ** 2))) < float(
        np.sqrt(np.mean(fast_gated[onset_slice] ** 2))
    )
    # Slower hold+release keeps more tail energy 90..150 ms after the loud burst ends
    tail_start = n1 + n2 + int(0.09 * sr)
    tail_end = n1 + n2 + int(0.15 * sr)
    assert float(np.sqrt(np.mean(slow_gated[tail_start:tail_end] ** 2))) > float(
        np.sqrt(np.mean(fast_gated[tail_start:tail_end] ** 2))
    )
    # Faster hold/release has higher closed percentage
    assert closed_fast > closed_slow


def test_preprocess_audio_and_web_ab_reprocess_flow() -> None:
    audio, sr = generate_demo_vocal(sr=TARGET_SR)
    rng = np.random.default_rng(99)
    noisy = (audio[: sr * 3] + 0.015 * rng.standard_normal(sr * 3)).astype(np.float32)

    out = preprocess_audio(noisy, sr, DenoiseConfig(enabled=True, gate_enabled=True))
    assert out.stats.enabled is True
    assert out.stats.noise_reduction_db > 3.0

    client = TestClient(create_app())
    meta = client.get("/api/meta").json()
    assert "default_denoise" in meta

    wav_bytes = audio_to_wav_bytes(noisy, sr=sr)
    res_up = client.post(
        "/api/analyze",
        files={"file": ("noisy.wav", wav_bytes, "audio/wav")},
    )
    assert res_up.status_code == 200
    body = res_up.json()
    session_id = body["session_id"]
    assert body["analysis"]["denoise_stats"]["enabled"] is True
    assert len(body["analysis"]["gate_envelope"]) > 50

    # Both raw and processed audio streams should work for A/B playback
    raw_res = client.get(body["raw_audio_url"])
    proc_res = client.get(body["audio_url"])
    assert raw_res.status_code == 200 and raw_res.content[:4] == b"RIFF"
    assert proc_res.status_code == 200 and proc_res.content[:4] == b"RIFF"
    assert raw_res.content != proc_res.content

    # Reprocess with stronger gate threshold without re-uploading
    re_start = client.post(
        f"/api/sessions/{session_id}/reprocess",
        json={
            "denoise": {
                "enabled": True,
                "highpass_hz": 90.0,
                "denoise_strength": 0.65,
                "gate_enabled": True,
                "gate_threshold_db": -30.0,
                "gate_attack_ms": 15.0,
                "gate_hold_ms": 50.0,
                "gate_release_ms": 150.0,
                "gate_range_db": -50.0,
            },
            "params": {},
            "auto_calibrate": True,
        },
    )
    assert re_start.status_code == 200
    job_id = re_start.json()["job_id"]

    final = None
    for _ in range(100):
        poll = client.get(f"/api/jobs/{job_id}").json()
        if poll["status"] == "done":
            final = poll["result"]
            break
        time.sleep(0.05)

    assert final is not None
    assert final["analysis"]["denoise_config"]["gate_threshold_db"] == -30.0
    assert final["analysis"]["denoise_config"]["gate_attack_ms"] == 15.0
