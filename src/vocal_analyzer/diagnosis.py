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
from vocal_analyzer.pipeline import AnalysisResult
from vocal_analyzer.registers import REGISTER_INFO, VocalRegister

logger = logging.getLogger("uvicorn.error")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

GEMINI_MODEL_OPTIONS: tuple[dict[str, str], ...] = (
    {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite (Free Tier 可用 · 默认)"},
    {"id": "gemini-3.1-flash-lite", "label": "Gemini 3.1 Flash-Lite (Free Tier 极速)"},
    {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen (Free/高并发可能 503)"},
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon (需 Paid Tier 配额)"},
    {"id": "gemini-4-argon", "label": "Gemini 4 Argon (需 Paid Tier 配额)"},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon (需 Paid Tier 配额)"},
)

VOCAL_COACH_SYSTEM_PROMPT = """你是一位资深的流行/现代声乐教练（精通 SLS、Estill、CVT 体系）
兼语音声学分析专家。
你将收到由逐帧声学 DSP 引擎提取的结构化演唱分析数据，包含全局统计、换声点（P1 一换 / P2 二换）、
声区切换事件，以及**每一个分段（segment）的详细声学与生理机能指标**。

请严格基于输入数据，输出一份专业、直观、可执行的中文 Markdown 声乐诊断报告。

### 指标解读规范
- **6 类声区**：胸声 (chest)、强混 (strong_mix)、平衡混 (balanced_mix)、
  弱混 (light_mix)、头声 (head)、假声 (falsetto)。
- **Weight (闭合/厚重度, 0–100%)**：越高表示声带振动质量越厚、越偏胸声/重闭合；
  结合 `H1-H2`（越低越厚）、`H1-A3`（越低越亮/谐波密）、`Slope`（越平越厚）。
- **Breathiness (气声度, 0–100%)**：越高表示声门漏气越多；
  结合 `HNR (dB)` 与 `CPP (dB)`（越低越漏气）。
- **Edge (声带边缘化, 0–100%, L1–L5 或 AIRY)**：有效边缘化需要
  「轻薄度 × 边缘闭合 × 声芯集中」；漏气假声会标为 `AIRY`（非有效边缘化）。
- **Larynx (喉位高低, -100%..+100%)**：负值=低喉位（声道拉长/醇厚），
  0=中立，正值=高喉位（声道缩短/偏亮或顶喉风险）。
- **Twang (咽音, 0–100%)**：2.2–4.2 kHz 咽腔/歌手共振峰集中度。
- **Tension (声带张力, 0–100%)**：综合闭合压迫、高音拉伸负荷、响度驱动与
  高喉拉扯风险（≥80% 为紧绷预警）。

### 报告输出结构要求
1. **## 1. 总体声音画像与核心结论**
   - 总结音域跨度、声区分布、换声点（P1/P2）表现，以及闭合、边缘化、喉位、咽音、
     张力的整体特征；给出 1–2 句最核心的诊断定性。
2. **## 2. 换声区（P1 / P2）与声区衔接分析**
   - 结合具体段落标签与时间戳，以及 `register_transitions` 数据，评估低→中→高音区的
     换声顺滑度与断层/拉胸/翻虚风险。
3. **## 3. 分段深度诊断（亮点与问题点）**
   - 逐段或按典型段落分组剖析（务必引用真实段落标签、音名和具体数值，如
     `H1-H2`、`HNR`、`边缘化`、`喉位`、`咽音`、`张力`）；
   - 明确区分「唱得好的参考段」和「需要修正的问题段」
     （顶喉、高张力挤卡、漏气未闭、边缘化不足、音准抖动等）。
4. **## 4. 针对性声乐训练建议**
   - 给出 3–5 条可立刻上手的练声动作（明确练声工具如吸管发声/哼鸣/气泡音/Nay咽音/
     叹气低喉位、目标音高区间如 `D4–G4`，以及在调试台上应观察哪些指标改善）。

### 严格格式规范（必须遵守）
- **禁止使用任何 LaTeX / `$...$` 数学公式语法**：所有音名、共振峰和指标必须直接写成纯文本或
  反引号代码，例如 `F4`、`D3–C5`、`F0`、`F1/F2/F3`、`H1-H2`、`≥ 80%`，
  绝对不要写成 `$F4$`、`$F_4$`、`$D_3 - C_5$`。
- **引用任意分段时，必须严格使用 `[Seg #N]` 格式**（其中 `N` 为输入 JSON 中该分段的 `index`，
  从 1 开始），例如 `[Seg #1]`、`[Seg #12]`；提及多个分段时请逐个写出（例如 `[Seg #4]`、
  `[Seg #5]`），不要合并写成 `[Seg #4-5]` 或「第4段」，因为前端会把每个 `[Seg #N]`
  渲染成可点击播放该分段的按钮。
- 提及具体时间点时，使用带 `s` 后缀的秒数格式（例如 `150.20s`）。

### 写作准则
- 只基于提供的数据做推断，不编造不存在的段落编号、时间戳或指标；
- 若录音跨度较窄或标注了低置信度自动校准，请如实提示；
- 语气专业、鼓励且直指要害，避免空泛套话。"""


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
) -> dict[str, Any]:
    """Assemble detailed global + per-segment acoustic & physiology context for the LLM."""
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
                    probs_avg[REGISTER_INFO[r].zh_name] = pct

        # Pre-computed acoustic flags to focus diagnosis on real vocal events
        flags: list[str] = []
        if max_tension >= 0.80 or seg.tension_level == "PRESSED":
            flags.append(f"高张力紧绷预警(峰值{int(round(max_tension * 100))}%)")
        if max_larynx >= 0.40 or seg.larynx_level == "HIGH":
            avg_l_pct = int(round(seg.avg_larynx_height * 100))
            max_l_pct = int(round(max_larynx * 100))
            flags.append(f"高喉位上提(均值{avg_l_pct:+}%, 峰值{max_l_pct:+}%)")
        if seg.larynx_level == "LOW":
            flags.append(f"低喉位稳定({int(round(seg.avg_larynx_height * 100)):+}%)")
        if seg.edge_level == "AIRY":
            flags.append(f"声门漏气未闭/偏假声(气声{int(round(seg.avg_breathiness * 100))}%)")
        if seg.twang_level == "STRONG" or max_twang >= 0.75:
            flags.append(f"强咽音聚焦(Twang均值{int(round(seg.avg_twang_degree * 100))}%)")
        if seg.avg_midi > params.passaggio_2_midi and seg.avg_weight >= 0.72:
            flags.append("超过P2仍保持高厚重闭合(强混/拉胸风险)")

        detailed_segments.append(
            {
                "index": idx,
                "time_range": f"{seg.start_s:.2f}s-{seg.end_s:.2f}s",
                "start_s": seg.start_s,
                "end_s": seg.end_s,
                "duration_s": seg.duration_s,
                "frame_count": len(seg_frames),
                "register": f"{reg_info.zh_name} ({reg_info.register.value})",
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
            transitions.append(
                {
                    "at_s": round(next_seg.start_s, 2),
                    "gap_s": gap_s,
                    "from": REGISTER_INFO[VocalRegister(prev_seg.register)].zh_name,
                    "to": REGISTER_INFO[VocalRegister(next_seg.register)].zh_name,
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
            "auto_calibration": (
                result.calibration.to_dict() if result.calibration is not None else None
            ),
            "vocal_separation": (
                result.separation_stats.to_dict()
                if result.separation_stats is not None and result.separation_stats.enabled
                else None
            ),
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


def build_user_prompt(context: dict[str, Any]) -> str:
    """Format the structured analysis context into the LLM user prompt."""
    ctx_json = json.dumps(context, ensure_ascii=False, indent=2)
    user_notes = context.get("recording", {}).get("user_notes")
    notes_block = (
        f"\n演唱者补充说明/本次练习目标：{user_notes}\n" if user_notes else ""
    )
    return (
        "请根据下面完整的演唱声学与逐段机能分析数据，生成详细的声乐诊断报告。"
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
) -> DiagnosisReport:
    """Call Google Gemini Interactions API via google-genai SDK to generate a vocal report."""
    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        raise ValueError(
            "未检测到 Gemini API Key。请在项目根目录 .env / 环境变量中设置 GEMINI_API_KEY，"
            "或在页面诊断面板中直接填入你的 API Key。"
        )

    context = build_diagnosis_context(result, filename=filename, user_notes=user_notes)
    user_prompt = build_user_prompt(context)

    from google import genai

    client = genai.Client(api_key=resolved_key)
    # Fail fast on 429 (e.g. Free Tier limit: 0) and 503 instead of silently sleeping
    # through google-genai's 4-attempt exponential backoff (~45s+ hang in the UI).
    sdk_cfg = getattr(client.interactions, "sdk_configuration", None)
    if sdk_cfg is not None and hasattr(sdk_cfg, "retry_config"):
        sdk_cfg.retry_config = None

    t0 = time.perf_counter()
    logger.info(
        "[diagnosis] calling Gemini model=%s segments=%d prompt_chars=%d",
        model,
        len(context["segments"]),
        len(user_prompt),
    )
    try:
        interaction = client.interactions.create(
            model=model,
            input=user_prompt,
            system_instruction=VOCAL_COACH_SYSTEM_PROMPT,
            generation_config={"temperature": 0.4},
            store=False,
            timeout=90.0,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        msg = str(exc)
        logger.warning("[diagnosis] Gemini error model=%s elapsed=%.2fs: %s", model, elapsed, msg)
        if "limit: 0" in msg and "Free Tier" in msg:
            raise RuntimeError(
                f"当前 API Key 为 Free Tier，模型 `{model}` 的免费配额为 0（需升级 Paid Tier）。"
                "请切换为 `gemini-3.5-flash-lite` 或 `gemini-3.1-flash-lite` 即可立即生成。"
            ) from exc
        if "503" in msg or "service_unavailable" in msg or "high demand" in msg:
            raise RuntimeError(
                f"模型 `{model}` 当前服务端拥挤（503）。"
                "请稍后重试，或切换为 `gemini-3.5-flash-lite`。"
            ) from exc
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
        system_instruction=VOCAL_COACH_SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )
