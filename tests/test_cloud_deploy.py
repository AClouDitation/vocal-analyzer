"""Tests for free cloud deployment (CORS, health, upload guard, remote ZeroGPU)."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from vocal_analyzer.separation import (
    SeparationConfig,
    get_separation_runtime_info,
    separate_vocals,
)
from vocal_analyzer.web.app import create_app


def test_health_and_default_cors_for_github_pages(monkeypatch) -> None:
    monkeypatch.delenv("VOCAL_ANALYZER_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("VOCAL_ANALYZER_SEPARATION_SPACE", raising=False)
    app = create_app()
    client = TestClient(app)

    origin = "https://aclouditation.github.io"
    res = client.get("/api/health", headers={"Origin": origin})
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == origin
    body = res.json()
    assert body["status"] == "ok"
    assert body["remote_separation_space"] is None
    assert body["max_upload_mb"] > 0

    preflight = client.options(
        "/api/jobs/analyze",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == origin


def test_custom_cors_origin_override(monkeypatch) -> None:
    monkeypatch.setenv("VOCAL_ANALYZER_CORS_ORIGINS", "https://example.org, https://vocal.test")
    app = create_app()
    client = TestClient(app)

    res = client.get("/api/health", headers={"Origin": "https://vocal.test"})
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "https://vocal.test"

    blocked = client.get("/api/health", headers={"Origin": "https://evil.invalid"})
    assert blocked.status_code == 200
    assert blocked.headers.get("access-control-allow-origin") is None


def test_upload_size_limit_returns_413(monkeypatch) -> None:
    monkeypatch.setenv("VOCAL_ANALYZER_MAX_UPLOAD_MB", "1")
    app = create_app()
    client = TestClient(app)
    oversized = b"0" * (1024 * 1024 + 64)

    for endpoint in ("/api/analyze", "/api/jobs/analyze"):
        res = client.post(
            endpoint,
            files={"file": ("big.wav", oversized, "audio/wav")},
        )
        assert res.status_code == 413
        assert "maximum allowed size" in res.json()["detail"].lower()


def test_remote_zerogpu_separation_delegation(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VOCAL_ANALYZER_SEPARATION_SPACE", "tester/vocal-analyzer-separator")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")

    calls: list[dict[str, object]] = []
    out_wav = tmp_path / "separated_vocals.wav"

    # Build a synthetic clean vocal output that the fake remote Space returns
    sr = 22050
    t_arr = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    clean_vocal = (0.3 * np.sin(2.0 * np.pi * 220.0 * t_arr)).astype(np.float32)
    sf.write(str(out_wav), clean_vocal, sr, subtype="PCM_16")

    fake_mod = types.ModuleType("gradio_client")

    class _FakeClient:
        def __init__(self, space_id: str, token: str | None = None) -> None:
            calls.append({"init_space": space_id, "token": token})

        def predict(self, **kwargs):
            calls.append({"predict": kwargs})
            return str(out_wav)

    fake_mod.Client = _FakeClient  # type: ignore[attr-defined]
    fake_mod.handle_file = lambda p: f"FILE::{p}"  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "gradio_client", fake_mod)
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: (
            object() if name == "gradio_client" else orig_find_spec(name, *a, **kw)
        ),
    )

    info = get_separation_runtime_info()
    assert info["available"] is True
    assert info["cuda_available"] is True
    assert info["device"] == "HF ZeroGPU (Remote)"
    assert info["remote_space"] == "tester/vocal-analyzer-separator"

    mixed = (clean_vocal + 0.25 * np.sin(2.0 * np.pi * 80.0 * t_arr)).astype(np.float32)
    out = separate_vocals(
        mixed,
        sr=sr,
        config=SeparationConfig(enabled=True, model="bs_roformer_1297"),
    )

    assert out.stats.enabled is True
    assert out.stats.device == "HF ZeroGPU (Remote)"
    assert out.stats.removed_energy_pct > 0.0
    assert out.audio.shape == (len(mixed),)
    assert len(calls) == 2
    assert calls[0] == {
        "init_space": "tester/vocal-analyzer-separator",
        "token": "hf_test_token",
    }
    predict_kwargs = calls[1]["predict"]
    assert isinstance(predict_kwargs, dict)
    assert predict_kwargs["model_id"] == "bs_roformer_1297"
    assert predict_kwargs["api_name"] == "/separate_vocals"
    assert str(predict_kwargs["audio_path"]).startswith("FILE::")


def test_index_loads_config_before_i18n_and_app() -> None:
    app = create_app()
    client = TestClient(app)
    html = client.get("/").text
    cfg_idx = html.index("/static/config.js")
    i18n_idx = html.index("/static/i18n.js")
    app_idx = html.index("/static/app.js")
    assert cfg_idx < i18n_idx < app_idx
