"""Lightweight localization (i18n) framework supporting ``zh-CN`` and ``en-US``.

Locale message catalogs live as flat JSON key/value files under
``vocal_analyzer/locales/<locale>.json`` so both the Python backend (CLI, API,
LLM diagnosis prompts, progress stages) and the Web UI share one single source
of truth.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

LOCALES_DIR = Path(__file__).parent / "locales"

DEFAULT_LOCALE = "en-US"
SUPPORTED_LOCALES: tuple[str, ...] = ("en-US", "zh-CN")

LOCALE_METADATA: tuple[dict[str, str], ...] = (
    {"code": "en-US", "label": "English (US)", "short": "EN"},
    {"code": "zh-CN", "label": "简体中文", "short": "中文"},
)


class _SafeFormatDict(dict[str, object]):
    """Keep unresolved ``{placeholders}`` intact instead of raising KeyError."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def normalize_locale(locale: str | None, fallback: str = DEFAULT_LOCALE) -> str:
    """Normalize a locale code or HTTP ``Accept-Language`` header to a supported locale."""
    if not locale or not locale.strip():
        return fallback

    # Handle Accept-Language lists such as "en-US,en;q=0.9,zh-CN;q=0.8"
    for raw_part in locale.split(","):
        tag = raw_part.split(";")[0].strip().replace("_", "-").lower()
        if not tag:
            continue
        if tag in {"zh-cn", "zh-hans", "zh-hans-cn", "zh-sg"} or tag == "zh":
            return "zh-CN"
        if tag in {"en-us", "en"} or tag.startswith("en-"):
            return "en-US"
        if tag.startswith("zh-"):
            return "zh-CN"

    return fallback


def resolve_default_locale() -> str:
    """Resolve default locale from ``VOCAL_ANALYZER_LANG`` environment variable."""
    return normalize_locale(os.getenv("VOCAL_ANALYZER_LANG"), fallback=DEFAULT_LOCALE)


@lru_cache(maxsize=8)
def load_catalog(locale: str = DEFAULT_LOCALE) -> dict[str, str]:
    """Load and cache the flat translation dictionary for ``locale``."""
    canonical = normalize_locale(locale)
    path = LOCALES_DIR / f"{canonical}.json"
    if not path.exists():
        path = LOCALES_DIR / f"{DEFAULT_LOCALE}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Locale catalog must be a JSON object: {path}")
    return {str(k): str(v) for k, v in raw.items()}


def t(key: str, locale: str | None = None, **kwargs: object) -> str:
    """Translate ``key`` in ``locale`` with fallback to ``DEFAULT_LOCALE`` and safe formatting."""
    canonical = normalize_locale(locale) if locale is not None else DEFAULT_LOCALE
    catalog = load_catalog(canonical)
    template = catalog.get(key)
    if template is None and canonical != DEFAULT_LOCALE:
        template = load_catalog(DEFAULT_LOCALE).get(key)
    if template is None:
        template = key
    if not kwargs:
        return template
    try:
        return template.format_map(_SafeFormatDict(kwargs))
    except Exception:
        return template


@lru_cache(maxsize=8)
def load_prompt(name: str, locale: str = DEFAULT_LOCALE) -> str:
    """Load a localized prompt markdown template from ``locales/prompts/``."""
    canonical = normalize_locale(locale)
    path = LOCALES_DIR / "prompts" / f"{name}.{canonical}.md"
    if not path.exists():
        path = LOCALES_DIR / "prompts" / f"{name}.{DEFAULT_LOCALE}.md"
    return path.read_text(encoding="utf-8").strip()


def get_locale_bundle(locale: str | None = None) -> dict[str, object]:
    """Return a JSON-serializable locale bundle for the Web UI or API clients."""
    canonical = normalize_locale(locale)
    merged = dict(load_catalog(DEFAULT_LOCALE))
    if canonical != DEFAULT_LOCALE:
        merged.update(load_catalog(canonical))
    return {
        "locale": canonical,
        "default_locale": DEFAULT_LOCALE,
        "supported_locales": list(LOCALE_METADATA),
        "messages": merged,
    }
