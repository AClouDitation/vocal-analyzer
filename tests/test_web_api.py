"""API tests for the FastAPI Web Debug Workbench."""

from __future__ import annotations

from fastapi.testclient import TestClient

from vocal_analyzer.audio import TARGET_SR, audio_to_wav_bytes, generate_demo_vocal
from vocal_analyzer.web.app import create_app


def test_web_index_and_meta() -> None:
    client = TestClient(create_app())

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "Vocal Analyzer" in res_html.text

    res_meta = client.get("/api/meta")
    assert res_meta.status_code == 200
    data = res_meta.json()
    assert len(data["registers"]) == 6
    assert len(data["edge_scale"]) == 5
    assert "male" in data["presets"]
    assert "female" in data["presets"]


def test_demo_session_audio_and_reclassify() -> None:
    client = TestClient(create_app())

    res_demo = client.post("/api/demo")
    assert res_demo.status_code == 200
    payload = res_demo.json()
    session_id = payload["session_id"]
    assert len(payload["analysis"]["segments"]) >= 6

    res_audio = client.get(payload["audio_url"])
    assert res_audio.status_code == 200
    assert res_audio.headers["content-type"] == "audio/wav"
    assert res_audio.content[:4] == b"RIFF"

    res_re = client.post(
        f"/api/sessions/{session_id}/reclassify",
        json={"passaggio_1_midi": 69.0, "passaggio_2_midi": 74.0, "weight_bias": -0.1},
    )
    assert res_re.status_code == 200
    updated = res_re.json()
    assert updated["analysis"]["params"]["passaggio_1_midi"] == 69.0


def test_upload_wav_and_reject_invalid_file() -> None:
    client = TestClient(create_app())
    audio, sr = generate_demo_vocal(sr=TARGET_SR)
    wav_bytes = audio_to_wav_bytes(audio[: sr * 2], sr=sr)

    res_ok = client.post(
        "/api/analyze",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["filename"] == "sample.wav"

    res_bad = client.post(
        "/api/analyze",
        files={"file": ("broken.wav", b"not-a-valid-audio-file", "audio/wav")},
    )
    assert res_bad.status_code == 400
