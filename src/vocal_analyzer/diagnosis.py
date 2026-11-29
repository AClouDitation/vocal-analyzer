"""LLM-powered vocal diagnosis report generation using Google Gemini."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from dotenv import load_dotenv

from vocal_analyzer.features import FrameFeatures, midi_to_note
from vocal_analyzer.i18n import DEFAULT_LOCALE, load_prompt, normalize_locale, t
from vocal_analyzer.pipeline import AnalysisResult
from vocal_analyzer.registers import REGISTER_INFO, VocalRegister

logger = logging.getLogger("uvicorn.error")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

GEMINI_MODEL_OPTIONS: tuple[dict[str, str], ...] = (
    {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite (Free Tier · Default)"},
    {"id": "gemini-3.1-flash-lite", "label": "Gemini 3.1 Flash-Lite (Free Tier Fast)"},
    {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen (Free / may 503 at peak)"},
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon (Paid Tier quota)"},
    {"id": "gemini-4-argon", "label": "Gemini 4 Argon (Paid Tier quota)"},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon (Paid Tier quota)"},
)


def get_vocal_coach_system_prompt(locale: str = DEFAULT_LOCALE) -> str:
    """Return the localized Gemini vocal coach system instruction."""
    return load_prompt("vocal_coach", normalize_locale(locale))


VOCAL_COACH_SYSTEM_PROMPT = get_vocal_coach_system_prompt("zh-CN")
VOCAL_COACH_SYSTEM_PROMPT_EN = get_vocal_coach_system_prompt("en-US")


@dataclass(slots=True)
class DiagnosisReport:
    """Generated LLM vocal diagnosis payload."""

    model: str
    report_markdown: str
    context: dict[str, Any]
    segment_count: int
    generated_at: str
    system_instruction: str = ""
    user_prompt: str = ""

    def to_dict(self, include_debug_prompt: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "report_markdown": self.report_markdown,
            "context": self.context,
            "segment_count": self.segment_count,
            "generated_at": self.generated_at,
        }
        if include_debug_prompt:
            payload["debug_prompt"] = {
                "model": self.model,
                "temperature": 0.4,
                "store": False,
                "system_instruction": self.system_instruction,
                "input": self.user_prompt,
            }
        return payload


def _safe_median(values: list[float | None], ndigits: int = 2) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return round(float(np.median(clean)), ndigits)


def _safe_mean(values: list[float | None], ndigits: int = 2) -> float | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return round(float(np.mean(clean)), ndigits)


def _safe_pct(val: float | None) -> int | None:
    if val is None:
        return None
    return int(round(val * 100.0))


def _pitch_trend(midis: list[float]) -> str:
    if len(midis) < 4:
        return "steady"
    q = max(1, len(midis) // 4)
    delta = float(np.median(midis[-q:]) - np.median(midis[:q]))
    if delta >= 1.5:
        return "ascending"
    if delta <= -1.5:
        return "descending"
    return "steady"


def _zone_label(avg_midi: float, p1: float, p2: float) -> str:
    if avg_midi < p1 - 0.5:
        return "below_P1"
    if avg_midi <= p2 + 0.5:
        return "P1_to_P2_bridge"
    return "above_P2"


def build_diagnosis_context(
    result: AnalysisResult,
    filename: str = "recording.wav",
    user_notes: str = "",
    locale: str = DEFAULT_LOCALE,
) -> dict[str, Any]:
    """Assemble detailed global + per-segment acoustic & physiology context for the LLM."""
    canonical = normalize_locale(locale)
    is_en = canonical == "en-US"
    frames = result.frames
    preds = result.predictions
    params = result.params

    voiced_pairs = [
        (f, p) for f, p in zip(frames, preds, strict=True) if f.voiced and p.voiced
    ]
    hop_s = params.hop_ms / 1000.0
    voiced_dur_s = round(len(voiced_pairs) * hop_s, 2)
    voiced_ratio = round(100.0 * voiced_dur_s / max(result.duration_s, 0.01), 1)

    all_midis = [f.midi for f, _ in voiced_pairs if f.midi is not None]
    if all_midis:
        min_m = float(np.percentile(all_midis, 2))
        max_m = float(np.percentile(all_midis, 98))
        pitch_range = {
            "low_note": midi_to_note(min_m),
            "high_note": midi_to_note(max_m),
            "low_midi": round(min_m, 1),
            "high_midi": round(max_m, 1),
            "span_semitones": round(max_m - min_m, 1),
        }
    else:
        pitch_range = None

    def _p90_pct(vals: list[float | None]) -> int | None:
        clean = [v for v in vals if v is not None]
        if not clean:
            return None
        return int(round(float(np.percentile(clean, 90)) * 100.0))

    global_summary = {
        "register_distribution_pct": result.distribution_pct,
        "avg_weight_pct": _safe_pct(_safe_mean([p.weight for _, p in voiced_pairs], 3)),
        "p90_weight_pct": _p90_pct([p.weight for _, p in voiced_pairs]),
        "avg_breathiness_pct": _safe_pct(_safe_mean([p.breathiness for _, p in voiced_pairs], 3)),
        "p90_breathiness_pct": _p90_pct([p.breathiness for _, p in voiced_pairs]),
        "avg_edge_pct": _safe_pct(_safe_mean([p.edge_degree for _, p in voiced_pairs], 3)),
        "avg_larynx_pct": _safe_pct(_safe_mean([p.larynx_height for _, p in voiced_pairs], 3)),
        "p90_larynx_pct": _p90_pct([p.larynx_height for _, p in voiced_pairs]),
        "avg_twang_pct": _safe_pct(_safe_mean([p.twang_degree for _, p in voiced_pairs], 3)),
        "p90_twang_pct": _p90_pct([p.twang_degree for _, p in voiced_pairs]),
        "avg_tension_pct": _safe_pct(_safe_mean([p.tension_degree for _, p in voiced_pairs], 3)),
        "p90_tension_pct": _p90_pct([p.tension_degree for _, p in voiced_pairs]),
        "median_h1_h2_db": _safe_median([f.h1_h2_db for f, _ in voiced_pairs]),
        "median_h1_a3_db": _safe_median([f.h1_a3_db for f, _ in voiced_pairs]),
        "median_slope_db_oct": _safe_median([f.spectral_slope_db_oct for f, _ in voiced_pairs]),
        "median_hnr_db": _safe_median([f.hnr_db for f, _ in voiced_pairs]),
        "median_cpp_db": _safe_median([f.cpp_db for f, _ in voiced_pairs]),
        "median_f1_hz": _safe_median([f.f1_hz for f, _ in voiced_pairs], 0),
        "median_f2_hz": _safe_median([f.f2_hz for f, _ in voiced_pairs], 0),
        "median_f3_hz": _safe_median([f.f3_hz for f, _ in voiced_pairs], 0),
    }

    # Detailed per-segment breakdown
    detailed_segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(result.segments, start=1):
        reg_enum = VocalRegister(seg.register)
        reg_info = REGISTER_INFO[reg_enum]

        seg_pairs = [
            (f, p)
            for f, p in zip(frames, preds, strict=True)
            if f.voiced and p.voiced and seg.start_s - 0.005 <= f.time_s <= seg.end_s + 0.005
        ]
        seg_frames: list[FrameFeatures] = [f for f, _ in seg_pairs]
        seg_preds = [p for _, p in seg_pairs]

        seg_midis = [f.midi for f in seg_frames if f.midi is not None]
        if seg_midis:
            s_min = float(np.min(seg_midis))
            s_max = float(np.max(seg_midis))
            pitch_std_cents = round(float(np.std(seg_midis)) * 100.0, 1)
            trend = _pitch_trend(seg_midis)
        else:
            s_min = seg.avg_midi
            s_max = seg.avg_midi
            pitch_std_cents = 0.0
            trend = "steady"

        # Compute max peaks inside segment to catch brief high-note strain/larynx spikes
        weights = [p.weight for p in seg_preds if p.weight is not None]
        breaths = [p.breathiness for p in seg_preds if p.breathiness is not None]
        larynxes = [p.larynx_height for p in seg_preds if p.larynx_height is not None]
        twangs = [p.twang_degree for p in seg_preds if p.twang_degree is not None]
        tensions = [p.tension_degree for p in seg_preds if p.tension_degree is not None]

        max_weight = max(weights) if weights else seg.avg_weight
        max_breath = max(breaths) if breaths else seg.avg_breathiness
        max_larynx = max(larynxes) if larynxes else seg.avg_larynx_height
        min_larynx = min(larynxes) if larynxes else seg.avg_larynx_height
        max_twang = max(twangs) if twangs else seg.avg_twang_degree
        max_tension = max(tensions) if tensions else seg.avg_tension_degree

        # Average 6-class probability breakdown (reveals borderline register blends)
        probs_avg: dict[str, int] = {}
        if seg_preds:
            for r in VocalRegister:
                avg_p = float(np.mean([p.probs.get(r.value, 0.0) for p in seg_preds]))
                pct = int(round(avg_p * 100.0))
                if pct >= 5:
                    reg_label = REGISTER_INFO[r].en_name if is_en else REGISTER_INFO[r].zh_name
                    probs_avg[reg_label] = pct

        # Pre-computed acoustic flags to focus diagnosis on real vocal events
        flags: list[str] = []
        if max_tension >= 0.80 or seg.tension_level == "PRESSED":
            flags.append(
                t("diagnosis.flags.highTension", canonical, pct=int(round(max_tension * 100)))
            )
        if max_larynx >= 0.40 or seg.larynx_level == "HIGH":
            avg_l_pct = f"{int(round(seg.avg_larynx_height * 100)):+}"
            max_l_pct = f"{int(round(max_larynx * 100)):+}"
            flags.append(
                t("diagnosis.flags.highLarynx", canonical, avg=avg_l_pct, max=max_l_pct)
            )
        if seg.larynx_level == "LOW":
            flags.append(
                t(
                    "diagnosis.flags.lowLarynx",
                    canonical,
                    avg=f"{int(round(seg.avg_larynx_height * 100)):+}",
                )
            )
        if seg.edge_level == "AIRY":
            flags.append(
                t("diagnosis.flags.airy", canonical, pct=int(round(seg.avg_breathiness * 100)))
            )
        if seg.twang_level == "STRONG" or max_twang >= 0.75:
            flags.append(
                t(
                    "diagnosis.flags.strongTwang",
                    canonical,
                    pct=int(round(seg.avg_twang_degree * 100)),
                )
            )
        if seg.avg_midi > params.passaggio_2_midi and seg.avg_weight >= 0.72:
            flags.append(t("diagnosis.flags.heavyAboveP2", canonical))

        reg_display = reg_info.en_name if is_en else reg_info.zh_name
        detailed_segments.append(
            {
                "index": idx,
                "time_range": f"{seg.start_s:.2f}s-{seg.end_s:.2f}s",
                "start_s": seg.start_s,
                "end_s": seg.end_s,
                "duration_s": seg.duration_s,
                "frame_count": len(seg_frames),
                "register": f"{reg_display} ({reg_info.register.value})",
                "confidence_pct": int(round(seg.confidence * 100.0)),
                "register_probs_pct": probs_avg,
                "pitch": {
                    "avg_note": seg.avg_note,
                    "avg_f0_hz": seg.avg_f0_hz,
                    "range": f"{midi_to_note(s_min)}-{midi_to_note(s_max)}",
                    "span_semitones": round(s_max - s_min, 1),
                    "trend": trend,
                    "std_cents": pitch_std_cents,
                    "zone_vs_passaggio": _zone_label(
                        seg.avg_midi,
                        params.passaggio_1_midi,
                        params.passaggio_2_midi,
                    ),
                },
                "acoustic_dsp": {
                    "rms_db": _safe_mean([f.rms_db for f in seg_frames], 1),
                    "rms_rel_db": _safe_mean([f.rms_rel_db for f in seg_frames], 1),
                    "h1_h2_db": _safe_median([f.h1_h2_db for f in seg_frames], 1),
                    "h1_a3_db": _safe_median([f.h1_a3_db for f in seg_frames], 1),
                    "slope_db_oct": _safe_median([f.spectral_slope_db_oct for f in seg_frames], 1),
                    "hnr_db": _safe_median([f.hnr_db for f in seg_frames], 1),
                    "cpp_db": _safe_median([f.cpp_db for f in seg_frames], 1),
                    "edge_core_db": _safe_median([f.edge_core_db for f in seg_frames], 1),
                    "twang_prominence_db": _safe_median(
                        [f.twang_prominence_db for f in seg_frames], 1
                    ),
                    "f1_hz": _safe_median([f.f1_hz for f in seg_frames], 0),
                    "f2_hz": _safe_median([f.f2_hz for f in seg_frames], 0),
                    "f3_hz": _safe_median([f.f3_hz for f in seg_frames], 0),
                },
                "physiology": {
                    "weight_avg_pct": int(round(seg.avg_weight * 100.0)),
                    "weight_max_pct": int(round(max_weight * 100.0)),
                    "breathiness_avg_pct": int(round(seg.avg_breathiness * 100.0)),
                    "breathiness_max_pct": int(round(max_breath * 100.0)),
                    "edge_avg_pct": int(round(seg.avg_edge_degree * 100.0)),
                    "edge_level": seg.edge_level,
                    "thinness_pct": _safe_pct(_safe_mean([p.thinness for p in seg_preds], 3)),
                    "closure_pct": _safe_pct(_safe_mean([p.closure for p in seg_preds], 3)),
                    "core_focus_pct": _safe_pct(_safe_mean([p.core_focus for p in seg_preds], 3)),
                    "larynx_avg_pct": int(round(seg.avg_larynx_height * 100.0)),
                    "larynx_min_pct": int(round(min_larynx * 100.0)),
                    "larynx_max_pct": int(round(max_larynx * 100.0)),
                    "larynx_level": seg.larynx_level,
                    "twang_avg_pct": int(round(seg.avg_twang_degree * 100.0)),
                    "twang_max_pct": int(round(max_twang * 100.0)),
                    "twang_level": seg.twang_level,
                    "tension_avg_pct": int(round(seg.avg_tension_degree * 100.0)),
                    "tension_max_pct": int(round(max_tension * 100.0)),
                    "tension_level": seg.tension_level,
                },
                "flags": flags,
            }
        )

    # Register transition events between consecutive segments
    transitions: list[dict[str, Any]] = []
    for prev_seg, next_seg in zip(result.segments[:-1], result.segments[1:], strict=True):
        gap_s = round(max(0.0, next_seg.start_s - prev_seg.end_s), 2)
        if prev_seg.register == next_seg.register and gap_s > 0.4:
            continue
        if prev_seg.register != next_seg.register:
            prev_info = REGISTER_INFO[VocalRegister(prev_seg.register)]
            next_info = REGISTER_INFO[VocalRegister(next_seg.register)]
            transitions.append(
                {
                    "at_s": round(next_seg.start_s, 2),
                    "gap_s": gap_s,
                    "from": prev_info.en_name if is_en else prev_info.zh_name,
                    "to": next_info.en_name if is_en else next_info.zh_name,
                    "pitch_change": f"{prev_seg.avg_note}->{next_seg.avg_note}",
                    "semitone_delta": round(next_seg.avg_midi - prev_seg.avg_midi, 1),
                    "weight_delta_pct": int(
                        round((next_seg.avg_weight - prev_seg.avg_weight) * 100.0)
                    ),
                    "larynx_delta_pct": int(
                        round((next_seg.avg_larynx_height - prev_seg.avg_larynx_height) * 100.0)
                    ),
                    "tension_delta_pct": int(
                        round((next_seg.avg_tension_degree - prev_seg.avg_tension_degree) * 100.0)
                    ),
                }
            )

    cal_dict = result.calibration.to_dict() if result.calibration is not None else None
    if cal_dict is not None and result.calibration is not None:
        cal = result.calibration
        if cal.method == "transition":
            cal_dict["reason"] = t(
                "calibration.reasonTransition",
                canonical,
                low=cal.pitch_low_note or "—",
                high=cal.pitch_high_note or "—",
                span=f"{cal.pitch_range_semitones:.1f}",
                f3=f"{cal.larynx_neutral_f3_hz:.0f}",
            )
        elif cal.method == "tessitura_formant":
            cal_dict["reason"] = t(
                "calibration.reasonTessitura",
                canonical,
                low=cal.pitch_low_note or "—",
                high=cal.pitch_high_note or "—",
                span=f"{cal.pitch_range_semitones:.1f}",
                f3=f"{cal.larynx_neutral_f3_hz:.0f}",
            )
        else:
            cal_dict["reason"] = t("calibration.reasonFallback", canonical)

    sep_dict = (
        result.separation_stats.to_dict()
        if result.separation_stats is not None and result.separation_stats.enabled
        else None
    )
    if sep_dict is not None:
        lbl_key = f"separation.models.{sep_dict['model_id']}.label"
        localized_lbl = t(lbl_key, canonical)
        if localized_lbl != lbl_key:
            sep_dict["model_label"] = localized_lbl

    return {
        "recording": {
            "filename": filename,
            "duration_s": round(result.duration_s, 2),
            "voiced_duration_s": voiced_dur_s,
            "voiced_ratio_pct": voiced_ratio,
            "segment_count": len(detailed_segments),
            "pitch_range": pitch_range,
            "active_passaggi": {
                "P1": f"{midi_to_note(params.passaggio_1_midi)} ({params.passaggio_1_midi})",
                "P2": f"{midi_to_note(params.passaggio_2_midi)} ({params.passaggio_2_midi})",
                "larynx_neutral_f3_hz": params.larynx_neutral_f3_hz,
            },
            "auto_calibration": cal_dict,
            "vocal_separation": sep_dict,
            "user_notes": user_notes.strip() or None,
        },
        "global_summary": global_summary,
        "register_transitions": transitions,
        "segments": detailed_segments,
    }


def resolve_gemini_api_key(explicit_key: str | None = None) -> str | None:
    """Resolve Gemini API key from explicit override, .env, or environment."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    load_dotenv(override=False)
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def build_user_prompt(context: dict[str, Any], locale: str = DEFAULT_LOCALE) -> str:
    """Format the structured analysis context into the LLM user prompt."""
    canonical = normalize_locale(locale)
    ctx_json = json.dumps(context, ensure_ascii=False, indent=2)
    user_notes = context.get("recording", {}).get("user_notes")
    notes_block = (
        f"\n{t('diagnosis.userPromptNotes', canonical, notes=user_notes)}\n" if user_notes else ""
    )
    return (
        f"{t('diagnosis.userPromptIntro', canonical)}"
        f"{notes_block}\n"
        "```json\n"
        f"{ctx_json}\n"
        "```"
    )


def generate_vocal_diagnosis(
    result: AnalysisResult,
    filename: str = "recording.wav",
    model: str = DEFAULT_GEMINI_MODEL,
    api_key: str | None = None,
    user_notes: str = "",
    locale: str = DEFAULT_LOCALE,
) -> DiagnosisReport:
    """Call Google Gemini Interactions API via google-genai SDK to generate a vocal report."""
    canonical = normalize_locale(locale)
    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        raise ValueError(t("diagnosis.errMissingKey", canonical))

    context = build_diagnosis_context(
        result,
        filename=filename,
        user_notes=user_notes,
        locale=canonical,
    )
    system_prompt = get_vocal_coach_system_prompt(canonical)
    user_prompt = build_user_prompt(context, locale=canonical)

    from google import genai

    client = genai.Client(api_key=resolved_key)
    # Fail fast on 429 (e.g. Free Tier limit: 0) and 503 instead of silently sleeping
    # through google-genai's 4-attempt exponential backoff (~45s+ hang in the UI).
    sdk_cfg = getattr(client.interactions, "sdk_configuration", None)
    if sdk_cfg is not None and hasattr(sdk_cfg, "retry_config"):
        sdk_cfg.retry_config = None

    t0 = time.perf_counter()
    logger.info(
        "[diagnosis] calling Gemini model=%s locale=%s segments=%d prompt_chars=%d",
        model,
        canonical,
        len(context["segments"]),
        len(user_prompt),
    )
    try:
        interaction = client.interactions.create(
            model=model,
            input=user_prompt,
            system_instruction=system_prompt,
            generation_config={"temperature": 0.4},
            store=False,
            timeout=90.0,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        msg = str(exc)
        logger.warning("[diagnosis] Gemini error model=%s elapsed=%.2fs: %s", model, elapsed, msg)
        if "limit: 0" in msg and "Free Tier" in msg:
            raise RuntimeError(t("diagnosis.errFreeTier", canonical, model=model)) from exc
        if "503" in msg or "service_unavailable" in msg or "high demand" in msg:
            raise RuntimeError(t("diagnosis.err503", canonical, model=model)) from exc
        raise

    elapsed = time.perf_counter() - t0
    logger.info("[diagnosis] Gemini completed model=%s elapsed=%.2fs", model, elapsed)

    text = (interaction.output_text or "").strip()
    if not text:
        raise RuntimeError(f"Model '{model}' returned an empty diagnosis response.")

    return DiagnosisReport(
        model=model,
        report_markdown=text,
        context=context,
        segment_count=len(context["segments"]),
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        system_instruction=system_prompt,
        user_prompt=user_prompt,
    )
