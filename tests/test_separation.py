"""Tests for AI vocal source separation, caching, pipeline integration, and Web API."""

from __future__ import annotations

import json
import time

import numpy as np
from fastapi.testclient import TestClient

from vocal_analyzer.audio import TARGET_SR, audio_to_wav_bytes, generate_demo_vocal
from vocal_analyzer.cli import main as cli_main
from vocal_analyzer.denoise import DenoiseConfig
from vocal_analyzer.pipeline import analyze_audio
from vocal_analyzer.separation import (
    DEFAULT_SEPARATION_MODEL,
    SEPARATION_MODELS,
    SeparationConfig,
    get_separation_runtime_info,
    resolve_model_spec,
    separate_vocals,
)
from vocal_analyzer.web.app import create_app


def test_separation_model_registry_and_bypass() -> None:
    assert len(SEPARATION_MODELS) >= 4
    default_spec = resolve_model_spec(DEFAULT_SEPARATION_MODEL)
    assert default_spec.id == "bs_roformer_1297"
    assert default_spec.filename.endswith(".ckpt")

    # Resolve by exact filename or custom filename
    by_filename = resolve_model_spec(default_spec.filename)
    assert by_filename.id == default_spec.id
    custom = resolve_model_spec("custom_model.onnx")
    assert custom.filename == "custom_model.onnx"

    # Bypass returns exact copy without touching GPU/models
    sr = TARGET_SR
    x = np.linspace(-0.5, 0.5, sr // 2, dtype=np.float32)
    out = separate_vocals(x, sr=sr, config=SeparationConfig(enabled=False))
    assert out.stats.enabled is False
    assert out.stats.device == "bypass"
    assert np.allclose(out.audio, x)

    info = get_separation_runtime_info()
    assert "models" in info and len(info["models"]) == len(SEPARATION_MODELS)  # type: ignore[arg-type]


def test_separate_vocals_and_pipeline_with_mock_backend(monkeypatch) -> None:
    sr = TARGET_SR
    vocal, _ = generate_demo_vocal(sr=sr)
    vocal = vocal[: sr * 2]
    # Add loud low-frequency piano/accompaniment chord to create a stereo mix
    t = np.arange(vocal.size, dtype=np.float64) / sr
    accomp = (0.35 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    mix_stereo = np.stack([vocal + accomp, vocal - accomp], axis=1)

    called_models: list[str] = []

    def _fake_backend(audio, sample_rate, spec, use_autocast, progress_cb, **_kwargs):
        called_models.append(spec.id)
        if progress_cb is not None:
            progress_cb(0.5, f"mock separating {spec.id}")
        # Mid channel cancels out-of-phase accompaniment -> recovers clean vocal!
        if audio.ndim == 2:
            mid = 0.5 * (audio[:, 0] + audio[:, 1])
            return np.stack([mid, mid], axis=1).astype(np.float32)
        return (audio * 0.5).astype(np.float32)

    out = separate_vocals(
        mix_stereo,
        sr=sr,
        config=SeparationConfig(enabled=True, model="mel_roformer_1143"),
        backend_fn=_fake_backend,
    )
    assert out.stats.enabled is True
    assert out.stats.model_id == "mel_roformer_1143"
    assert out.stats.input_channels == 2
    assert out.stats.removed_energy_pct > 10.0
    assert called_models == ["mel_roformer_1143"]

    # End-to-end analyze_audio with mocked separation backend
    import vocal_analyzer.separation as sep_mod

    monkeypatch.setattr(sep_mod, "_run_audio_separator_backend", _fake_backend)
    wav_bytes = audio_to_wav_bytes(mix_stereo, sr=sr)
    res = analyze_audio(
        wav_bytes,
        separation_config=SeparationConfig(enabled=True, model="bs_roformer_1297"),
        denoise_config=DenoiseConfig(enabled=True),
    )
    assert res.separation_stats is not None and res.separation_stats.enabled is True
    assert res.separation_stats.model_id == "bs_roformer_1297"
    assert len(res.frames) > 20


def test_web_api_separation_stem_cache_and_three_way_audio(monkeypatch) -> None:
    import vocal_analyzer.separation as sep_mod

    call_count = 0

    def _fake_backend(audio, sample_rate, spec, use_autocast, progress_cb, **_kwargs):
        nonlocal call_count
        call_count += 1
        return (audio * 0.6).astype(np.float32)

    monkeypatch.setattr(sep_mod, "_run_audio_separator_backend", _fake_backend)

    client = TestClient(create_app())
    meta = client.get("/api/meta").json()
    assert "separation" in meta
    assert "default_separation" in meta
    assert len(meta["separation"]["models"]) >= 4

    audio, sr = generate_demo_vocal(sr=TARGET_SR)
    wav_bytes = audio_to_wav_bytes(audio[: sr * 2], sr=sr)

    res = client.post(
        "/api/analyze",
        files={"file": ("song.wav", wav_bytes, "audio/wav")},
        data={
            "separation_json": json.dumps({"enabled": True, "model": "bs_roformer_1297"}),
            "denoise_json": json.dumps({"enabled": True, "gate_enabled": True}),
        },
    )
    assert res.status_code == 200
    body = res.json()
    sid = body["session_id"]
    assert call_count == 1
    assert body["analysis"]["separation_stats"]["enabled"] is True
    assert body["analysis"]["separation_stats"]["model_id"] == "bs_roformer_1297"

    # All 3 audition audio streams must be valid WAVs (raw, vocals, processed)
    for key in ("raw_audio_url", "vocals_audio_url", "audio_url"):
        r = client.get(body[key])
        assert r.status_code == 200
        assert r.content[:4] == b"RIFF"

    # Reprocessing with the SAME separation model & new denoise must hit the stem cache (no rerun!)
    re_same = client.post(
        f"/api/sessions/{sid}/reprocess",
        json={
            "separation": {"enabled": True, "model": "bs_roformer_1297"},
            "denoise": {"enabled": True, "gate_threshold_db": -32.0},
            "params": {},
            "auto_calibrate": True,
        },
    )
    assert re_same.status_code == 200
    job_id = re_same.json()["job_id"]
    for _ in range(100):
        poll = client.get(f"/api/jobs/{job_id}").json()
        if poll["status"] == "done":
            break
        time.sleep(0.03)
    assert call_count == 1  # Cached vocal stem reused!

    # Switching to a DIFFERENT separation model must invoke backend once more
    re_diff = client.post(
        f"/api/sessions/{sid}/reprocess",
        json={
            "separation": {"enabled": True, "model": "mdx_voc_ft"},
            "denoise": {"enabled": True},
            "params": {},
            "auto_calibrate": True,
        },
    )
    assert re_diff.status_code == 200
    job_id2 = re_diff.json()["job_id"]
    final2 = None
    for _ in range(100):
        poll = client.get(f"/api/jobs/{job_id2}").json()
        if poll["status"] == "done":
            final2 = poll["result"]
            break
        time.sleep(0.03)
    assert final2 is not None
    assert call_count == 2
    assert final2["analysis"]["separation_stats"]["model_id"] == "mdx_voc_ft"


def test_cli_list_sep_models(capsys) -> None:
    rc = cli_main(["--list-sep-models"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "bs_roformer_1297" in out
    assert "mel_roformer_karaoke" in out
