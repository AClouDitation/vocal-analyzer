"""Tests for detailed per-segment diagnosis context and Gemini report generation."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from vocal_analyzer.audio import TARGET_SR, generate_demo_vocal
from vocal_analyzer.diagnosis import (
    DEFAULT_GEMINI_MODEL,
    build_diagnosis_context,
    build_user_prompt,
    generate_vocal_diagnosis,
)
from vocal_analyzer.pipeline import analyze_samples
from vocal_analyzer.web.app import create_app


def test_build_diagnosis_context_includes_rich_per_segment_data() -> None:
    audio, sr = generate_demo_vocal(sr=TARGET_SR)
    result = analyze_samples(audio, sr=sr, auto_calibrate=True)

    ctx = build_diagnosis_context(
        result,
        filename="scale_test.wav",
        user_notes="检查高音有没有顶喉和挤卡",
    )

    assert ctx["recording"]["filename"] == "scale_test.wav"
    assert ctx["recording"]["user_notes"] == "检查高音有没有顶喉和挤卡"
    assert ctx["recording"]["segment_count"] == len(result.segments)
    assert len(ctx["segments"]) == len(result.segments)
    assert len(ctx["register_transitions"]) >= 4

    for seg in ctx["segments"]:
        assert "time_range" in seg
        assert "pitch" in seg and "range" in seg["pitch"] and "zone_vs_passaggio" in seg["pitch"]
        assert "acoustic_dsp" in seg
        for key in ("h1_h2_db", "h1_a3_db", "hnr_db", "cpp_db", "edge_core_db"):
            assert key in seg["acoustic_dsp"]
        assert "physiology" in seg
        for key in (
            "weight_avg_pct",
            "breathiness_avg_pct",
            "edge_avg_pct",
            "edge_level",
            "larynx_avg_pct",
            "larynx_level",
            "twang_avg_pct",
            "tension_avg_pct",
            "tension_max_pct",
        ):
            assert key in seg["physiology"]
        assert isinstance(seg["flags"], list)

    prompt = build_user_prompt(ctx)
    assert "检查高音有没有顶喉和挤卡" in prompt
    assert "scale_test.wav" in prompt


def test_generate_vocal_diagnosis_calls_gemini_4_neon_and_errors_without_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    audio, sr = generate_demo_vocal(sr=TARGET_SR)
    result = analyze_samples(audio, sr=sr)

    with patch("vocal_analyzer.diagnosis.load_dotenv"):
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            generate_vocal_diagnosis(result, api_key=None)

    mock_interaction = MagicMock()
    mock_interaction.output_text = "## 1. 总体声音画像\n在 1.65s 进入强混，整体闭合良好。"
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = mock_interaction

    with patch("google.genai.Client", return_value=mock_client) as mock_cls:
        report = generate_vocal_diagnosis(
            result,
            filename="demo.wav",
            model=DEFAULT_GEMINI_MODEL,
            api_key="test-fake-key",
            user_notes="测试诊断",
        )

    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    mock_cls.assert_called_once_with(api_key="test-fake-key")
    call_kwargs = mock_client.interactions.create.call_args.kwargs
    assert call_kwargs["model"] == DEFAULT_GEMINI_MODEL
    assert call_kwargs["store"] is False
    assert "demo.wav" in call_kwargs["input"]
    assert report.model == DEFAULT_GEMINI_MODEL
    assert report.segment_count == len(result.segments)
    assert "总体声音画像" in report.report_markdown


def test_web_diagnosis_context_and_mocked_diagnose_endpoint() -> None:
    client = TestClient(create_app())
    demo_res = client.post("/api/demo?auto_calibrate=true")
    assert demo_res.status_code == 200
    session_id = demo_res.json()["session_id"]

    ctx_res = client.get(f"/api/sessions/{session_id}/diagnosis-context?user_notes=hello")
    assert ctx_res.status_code == 200
    ctx = ctx_res.json()["context"]
    assert ctx["recording"]["user_notes"] == "hello"
    assert len(ctx["segments"]) >= 6

    mock_interaction = MagicMock()
    mock_interaction.output_text = "## 1. 诊断测试\n在 6.20s 进入头声。"
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = mock_interaction

    with patch("google.genai.Client", return_value=mock_client):
        diag_res = client.post(
            f"/api/sessions/{session_id}/diagnose",
            json={
                "model": "gemini-4-neon",
                "api_key": "fake-key",
                "user_notes": "测试",
            },
        )
    assert diag_res.status_code == 200
    body = diag_res.json()
    assert body["model"] == "gemini-4-neon"
    assert "6.20s" in body["report_markdown"]
    assert body["segment_count"] == len(ctx["segments"])
    assert "debug_prompt" not in body


def test_debug_flag_exposes_full_prompt_in_api_and_cli() -> None:
    from vocal_analyzer.cli import build_parser

    parsed = build_parser().parse_args(["web", "--port", "8765", "--debug"])
    assert parsed.debug is True

    client = TestClient(create_app(debug=True))
    meta = client.get("/api/meta").json()
    assert meta["debug"] is True

    session_id = client.post("/api/demo?auto_calibrate=true").json()["session_id"]

    ctx_res = client.get(
        f"/api/sessions/{session_id}/diagnosis-context?user_notes=debug_check&model=gemini-4-neon"
    )
    assert ctx_res.status_code == 200
    ctx_body = ctx_res.json()
    assert "debug_prompt" in ctx_body
    assert "vocal coach" in ctx_body["debug_prompt"]["system_instruction"]
    assert "debug_check" in ctx_body["debug_prompt"]["input"]

    mock_interaction = MagicMock()
    mock_interaction.output_text = "## 1. Debug Report"
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = mock_interaction

    with patch("google.genai.Client", return_value=mock_client):
        diag_res = client.post(
            f"/api/sessions/{session_id}/diagnose",
            json={"model": "gemini-4-neon", "api_key": "fake-key", "user_notes": "debug_check"},
        )
    assert diag_res.status_code == 200
    body = diag_res.json()
    assert "debug_prompt" in body
    assert body["debug_prompt"]["model"] == "gemini-4-neon"
    assert "debug_check" in body["debug_prompt"]["input"]
    assert "vocal coach" in body["debug_prompt"]["system_instruction"]
    assert "[Seg #N]" in body["debug_prompt"]["system_instruction"]
    assert "Do NOT use LaTeX" in body["debug_prompt"]["system_instruction"]
