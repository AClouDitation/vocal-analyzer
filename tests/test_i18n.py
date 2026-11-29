"""Tests for the localization (i18n) framework (zh-CN and en-US)."""

from __future__ import annotations

import re

from fastapi.testclient import TestClient

from vocal_analyzer.cli import main as cli_main
from vocal_analyzer.diagnosis import (
    VOCAL_COACH_SYSTEM_PROMPT,
    VOCAL_COACH_SYSTEM_PROMPT_EN,
    build_user_prompt,
    get_vocal_coach_system_prompt,
)
from vocal_analyzer.i18n import (
    DEFAULT_LOCALE,
    SUPPORTED_LOCALES,
    get_locale_bundle,
    load_catalog,
    normalize_locale,
    t,
)
from vocal_analyzer.web.app import create_app

_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")


def test_locale_catalogs_have_full_key_and_placeholder_parity() -> None:
    assert DEFAULT_LOCALE == "en-US"
    assert set(SUPPORTED_LOCALES) == {"zh-CN", "en-US"}
    zh = load_catalog("zh-CN")
    en = load_catalog("en-US")

    assert len(zh) > 120
    assert set(zh.keys()) == set(en.keys()), (
        f"Missing in en-US: {set(zh) - set(en)} | Missing in zh-CN: {set(en) - set(zh)}"
    )

    for key in zh:
        assert zh[key].strip(), f"Empty zh-CN translation for {key}"
        assert en[key].strip(), f"Empty en-US translation for {key}"
        zh_vars = set(_PLACEHOLDER_RE.findall(zh[key]))
        en_vars = set(_PLACEHOLDER_RE.findall(en[key]))
        assert zh_vars == en_vars, (
            f"Placeholder mismatch for '{key}': zh-CN={zh_vars} vs en-US={en_vars}"
        )


def test_normalize_locale_and_translation_fallback() -> None:
    assert normalize_locale("zh") == "zh-CN"
    assert normalize_locale("zh_CN") == "zh-CN"
    assert normalize_locale("zh-Hans-CN") == "zh-CN"
    assert normalize_locale("en") == "en-US"
    assert normalize_locale("en_US") == "en-US"
    assert normalize_locale("en-GB") == "en-US"
    assert normalize_locale("en-US,en;q=0.9,zh-CN;q=0.8") == "en-US"
    assert normalize_locale("zh-CN,zh;q=0.9,en;q=0.8") == "zh-CN"
    assert normalize_locale("fr-FR") == DEFAULT_LOCALE
    assert normalize_locale(None) == DEFAULT_LOCALE

    assert t("transport.play", "zh-CN") == "▶ 播放"
    assert t("transport.play", "en-US") == "▶ Play"
    assert t("diagnosis.readyHint", "en-US", count=12, model="gemini-3.5-flash-lite").startswith(
        "Ready (12 segments)"
    )
    # Unknown key returns key itself; missing format arg does not raise
    assert t("nonexistent.key", "en-US") == "nonexistent.key"
    assert "{model}" in t("diagnosis.readyHint", "en-US", count=5)


def test_web_i18n_endpoints_and_bilingual_diagnosis_prompt() -> None:
    client = TestClient(create_app(debug=True))

    res_en = client.get("/api/i18n/en-US")
    assert res_en.status_code == 200
    bundle_en = res_en.json()
    assert bundle_en["locale"] == "en-US"
    assert bundle_en["messages"]["transport.play"] == "▶ Play"

    res_zh = client.get("/api/i18n/zh-CN")
    assert res_zh.status_code == 200
    assert res_zh.json()["messages"]["transport.play"] == "▶ 播放"

    res_header = client.get("/api/i18n", headers={"Accept-Language": "en-US,en;q=0.9"})
    assert res_header.status_code == 200
    assert res_header.json()["locale"] == "en-US"

    res_meta = client.get("/api/meta?lang=en-US")
    assert res_meta.status_code == 200
    meta = res_meta.json()
    assert meta["i18n"]["locale"] == "en-US"
    assert len(meta["i18n"]["supported_locales"]) == 2

    # Demo session + bilingual debug prompt check
    demo = client.post("/api/demo").json()
    sid = demo["session_id"]

    ctx_en = client.get(f"/api/sessions/{sid}/diagnosis-context?locale=en-US").json()
    assert ctx_en["debug_prompt"]["locale"] == "en-US"
    assert "English Markdown" in ctx_en["debug_prompt"]["system_instruction"]
    assert "Please generate a detailed vocal diagnosis report" in ctx_en["debug_prompt"]["input"]
    # Zero Chinese characters may leak into en-US context JSON or debug prompt
    import json

    en_blob = json.dumps(ctx_en, ensure_ascii=False)
    leaks = re.findall(r"[\u4e00-\u9fff]+", en_blob)
    assert not leaks, f"Unexpected Chinese text leaked into en-US context: {leaks}"

    ctx_zh = client.get(f"/api/sessions/{sid}/diagnosis-context?locale=zh-CN").json()
    assert ctx_zh["debug_prompt"]["locale"] == "zh-CN"
    assert "中文 Markdown" in ctx_zh["debug_prompt"]["system_instruction"]


def test_bilingual_diagnosis_prompt_helpers_and_cli_lang(capsys) -> None:
    assert get_vocal_coach_system_prompt("zh-CN") == VOCAL_COACH_SYSTEM_PROMPT
    assert get_vocal_coach_system_prompt("en-US") == VOCAL_COACH_SYSTEM_PROMPT_EN

    sample_ctx = {"recording": {"filename": "test.wav", "user_notes": "check mix"}, "segments": []}
    assert "Singer notes" in build_user_prompt(sample_ctx, locale="en-US")
    assert "演唱者补充说明" in build_user_prompt(sample_ctx, locale="zh-CN")

    rc_en = cli_main(["--lang", "en-US", "--list-registers"])
    assert rc_en == 0
    out_en = capsys.readouterr().out
    assert "Supported vocal registers:" in out_en
    assert "Chest Voice" in out_en

    rc_zh = cli_main(["--lang", "zh-CN", "--list-registers"])
    assert rc_zh == 0
    out_zh = capsys.readouterr().out
    assert "支持的 6 类声区" in out_zh

    bundle = get_locale_bundle("en-US")
    assert bundle["locale"] == "en-US"


def test_no_hardcoded_chinese_outside_locale_resources() -> None:
    """Guard against hardcoded Chinese text leaking back into Python/HTML/JS/CSS source files."""
    from pathlib import Path

    src_root = Path(__file__).resolve().parents[1] / "src" / "vocal_analyzer"
    # Allowlist: only native language selector labels and the Chinese citation regex in app.js
    allow_patterns = (
        '{"code": "zh-CN", "label": "简体中文", "short": "中文"}',
        '{ code: "zh-CN", label: "简体中文", short: "中文" }',
        '<button class="lang-btn" data-lang="zh-CN" type="button">中文</button>',
        "第\\s*(\\d+)\\s*段",
        "第N段",
    )

    offenders: list[str] = []
    for path in sorted(src_root.rglob("*")):
        if not path.is_file() or "locales" in path.parts:
            continue
        if path.suffix not in {".py", ".js", ".html", ".css"}:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if re.search(r"[\u4e00-\u9fff]", line):
                if any(pat in line for pat in allow_patterns):
                    continue
                offenders.append(f"{path.relative_to(src_root)}:{lineno}: {line.strip()}")

    assert not offenders, "Hardcoded Chinese text found outside locales/:\n" + "\n".join(offenders)
