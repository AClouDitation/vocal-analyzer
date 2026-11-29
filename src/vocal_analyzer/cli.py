"""Command-line interface for vocal-analyzer."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from vocal_analyzer import __version__
from vocal_analyzer.classifier import VOICE_PRESETS, ClassifierParams
from vocal_analyzer.denoise import DenoiseConfig
from vocal_analyzer.diagnosis import (
    DEFAULT_GEMINI_MODEL,
    build_diagnosis_context,
    generate_vocal_diagnosis,
)
from vocal_analyzer.i18n import (
    DEFAULT_LOCALE,
    SUPPORTED_LOCALES,
    normalize_locale,
    resolve_default_locale,
    t,
)
from vocal_analyzer.pipeline import analyze_audio
from vocal_analyzer.registers import REGISTER_INFO, VocalRegister
from vocal_analyzer.separation import (
    DEFAULT_SEPARATION_MODEL,
    SEPARATION_MODELS,
    SeparationConfig,
    get_separation_runtime_info,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vocal-analyzer",
        description="Analyze vocal recordings to identify singing registers.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--list-registers",
        action="store_true",
        help="List all supported vocal registers and exit.",
    )
    parser.add_argument(
        "--list-sep-models",
        action="store_true",
        help="List available AI vocal separation models and compute device, then exit.",
    )
    parser.add_argument(
        "--lang",
        default=None,
        choices=SUPPORTED_LOCALES,
        help=f"Display & diagnosis language ({', '.join(SUPPORTED_LOCALES)}; default: en-US).",
    )

    subparsers = parser.add_subparsers(dest="command")

    # Subcommand: web
    web_parser = subparsers.add_parser(
        "web",
        help="Launch the interactive Web debug workbench.",
    )
    web_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    web_parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    web_parser.add_argument("--reload", action="store_true", help="Enable auto-reload for dev")
    web_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug UI features (e.g., full LLM prompt inspector dropdown).",
    )

    # Subcommand: analyze
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analyze a local audio file from the command line.",
    )
    analyze_parser.add_argument("audio_path", type=Path, help="Path to audio file (WAV/FLAC/MP3)")
    analyze_parser.add_argument(
        "--preset",
        choices=("auto", *VOICE_PRESETS.keys()),
        default="auto",
        help="Voice range preset or 'auto' to estimate personal P1/P2/F3 (default: auto)",
    )
    analyze_parser.add_argument(
        "--separate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Separate clean vocal track via AI model before analysis (default: --separate).",
    )
    analyze_parser.add_argument(
        "--sep-model",
        default=DEFAULT_SEPARATION_MODEL,
        help=(
            f"Vocal separation model ID or filename (default: {DEFAULT_SEPARATION_MODEL}). "
            f"Choices: {', '.join(m.id for m in SEPARATION_MODELS)}"
        ),
    )
    analyze_parser.add_argument(
        "--denoise",
        action="store_true",
        help="Enable HPF + spectral denoise + Attack/Hold/Release noise gate before analysis.",
    )
    analyze_parser.add_argument(
        "--gate-threshold",
        type=float,
        default=-40.0,
        help="Noise gate threshold in dBFS (default: -40.0)",
    )
    analyze_parser.add_argument(
        "--gate-attack",
        type=float,
        default=8.0,
        help="Noise gate attack time in ms (default: 8.0)",
    )
    analyze_parser.add_argument(
        "--gate-release",
        type=float,
        default=120.0,
        help="Noise gate release time in ms (default: 120.0)",
    )
    analyze_parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full JSON analysis output.",
    )

    # Subcommand: diagnose
    diag_parser = subparsers.add_parser(
        "diagnose",
        help="Generate an LLM vocal diagnosis report using Gemini.",
    )
    diag_parser.add_argument("audio_path", type=Path, help="Path to audio file (WAV/FLAC/MP3)")
    diag_parser.add_argument(
        "--preset",
        choices=("auto", *VOICE_PRESETS.keys()),
        default="auto",
        help="Voice range preset or 'auto' (default: auto)",
    )
    diag_parser.add_argument(
        "--separate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Separate clean vocal track via AI model before analysis (default: --separate).",
    )
    diag_parser.add_argument(
        "--sep-model",
        default=DEFAULT_SEPARATION_MODEL,
        help=f"Vocal separation model ID or filename (default: {DEFAULT_SEPARATION_MODEL})",
    )
    diag_parser.add_argument(
        "--model",
        default=DEFAULT_GEMINI_MODEL,
        help=f"Gemini model ID (default: {DEFAULT_GEMINI_MODEL})",
    )
    diag_parser.add_argument(
        "--notes",
        default="",
        help="Optional singer goal or context notes for the vocal coach.",
    )
    diag_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save Markdown report (or JSON with --context-only).",
    )
    diag_parser.add_argument(
        "--context-only",
        action="store_true",
        help="Print/save the detailed per-segment diagnosis context JSON without calling the API.",
    )
    diag_parser.add_argument(
        "--debug",
        action="store_true",
        help="Print the full system and user prompts sent to Gemini.",
    )

    return parser


def format_register_table(locale: str = DEFAULT_LOCALE) -> str:
    canonical = normalize_locale(locale)
    lines = [t("cli.supportedRegisters", canonical)]
    for register in VocalRegister:
        info = REGISTER_INFO[register]
        primary = info.en_name if canonical == "en-US" else info.zh_name
        secondary = info.zh_name if canonical == "en-US" else info.en_name
        lines.append(
            f"  - {info.register.value:13s} | {primary} ({secondary}): {info.summary}"
        )
    return "\n".join(lines)


def format_separation_models_table(locale: str = DEFAULT_LOCALE) -> str:
    canonical = normalize_locale(locale)
    info = get_separation_runtime_info()
    lines = [
        t("cli.sepRuntime", canonical, available=info["available"], device=info["device"]),
        t("cli.sepModelDir", canonical, dir=info["model_dir"]),
        t("cli.sepModelsHeader", canonical),
    ]
    for m in info["models"]:  # type: ignore[union-attr]
        tag = "[cached]" if m["cached"] else "[auto-download]"
        label = t(f"separation.models.{m['id']}.label", canonical)
        if label.startswith("separation.models."):
            label = str(m["label"])
        lines.append(f"  - {m['id']:22s} | {tag:15s} | {label} ({m['filename']})")
    return "\n".join(lines)


def _cmd_analyze(
    audio_path: Path,
    preset: str,
    json_out: Path | None,
    denoise_config: DenoiseConfig | None = None,
    separation_config: SeparationConfig | None = None,
    locale: str = DEFAULT_LOCALE,
) -> int:
    if not audio_path.exists():
        raise SystemExit(f"Audio file not found: {audio_path}")

    canonical = normalize_locale(locale)
    is_en = canonical == "en-US"
    auto_cal = preset == "auto"
    params = ClassifierParams() if auto_cal else ClassifierParams.from_preset(preset)
    result = analyze_audio(
        audio_path,
        params=params,
        auto_calibrate=auto_cal,
        denoise_config=denoise_config,
        separation_config=separation_config,
    )

    print(f"File: {audio_path} ({result.duration_s:.2f}s @ {result.sample_rate} Hz)")
    if result.separation_stats is not None and result.separation_stats.enabled:
        sp = result.separation_stats
        lbl = t(f"separation.models.{sp.model_id}.label", canonical)
        if lbl.startswith("separation.models."):
            lbl = sp.model_label
        print(
            f"Vocal Separation: {lbl} [{sp.device}] in {sp.elapsed_s:.2f}s "
            f"(removed {sp.removed_energy_pct:.1f}% non-vocal energy)"
        )
    if result.denoise_stats is not None and result.denoise_stats.enabled:
        st = result.denoise_stats
        print(
            f"Denoise/Gate: noise floor {st.noise_floor_before_db:.1f} -> "
            f"{st.noise_floor_after_db:.1f} dBFS (-{st.noise_reduction_db:.1f} dB), "
            f"gate closed {st.gate_closed_pct:.1f}%"
        )
    if result.calibration is not None:
        cal = result.calibration
        print(
            f"Auto-Calibration: P1={cal.passaggio_1_note} ({cal.passaggio_1_midi}), "
            f"P2={cal.passaggio_2_note} ({cal.passaggio_2_midi}), "
            f"F3={cal.larynx_neutral_f3_hz:.0f} Hz, conf={cal.confidence * 100:.0f}%"
        )
    print("Distribution:")
    for reg in VocalRegister:
        pct = result.distribution_pct.get(reg.value, 0.0)
        if pct > 0:
            info = REGISTER_INFO[reg]
            r_lbl = info.en_name if is_en else info.zh_name
            print(f"  {r_lbl:12s} ({reg.value:12s}): {pct:5.1f}%")

    print("\nSegments:")
    for idx, seg in enumerate(result.segments, start=1):
        info = REGISTER_INFO[VocalRegister(seg.register)]
        r_lbl = info.en_name if is_en else info.zh_name
        print(
            f"  {idx:2d}. {seg.start_s:6.2f}s - {seg.end_s:6.2f}s | "
            f"{r_lbl:12s} ({seg.confidence * 100:4.0f}%) | "
            f"{seg.avg_note:3s} ({seg.avg_f0_hz:5.1f} Hz) | "
            f"W {seg.avg_weight * 100:3.0f}% | B {seg.avg_breathiness * 100:3.0f}% | "
            f"Edge {seg.avg_edge_degree * 100:3.0f}%({seg.edge_level}) | "
            f"Larynx {seg.avg_larynx_height:+.2f}({seg.larynx_level}) | "
            f"Twang {seg.avg_twang_degree * 100:3.0f}% | "
            f"Tens {seg.avg_tension_degree * 100:3.0f}%"
        )

    if json_out is not None:
        json_out.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False), "utf-8")
        print(f"\nSaved JSON analysis to {json_out}")

    return 0


def _cmd_diagnose(
    audio_path: Path,
    preset: str,
    model: str,
    notes: str,
    out: Path | None,
    context_only: bool,
    debug: bool = False,
    separation_config: SeparationConfig | None = None,
    locale: str = DEFAULT_LOCALE,
) -> int:
    if not audio_path.exists():
        raise SystemExit(f"Audio file not found: {audio_path}")

    auto_cal = preset == "auto"
    params = ClassifierParams() if auto_cal else ClassifierParams.from_preset(preset)
    result = analyze_audio(
        audio_path,
        params=params,
        auto_calibrate=auto_cal,
        separation_config=separation_config,
    )

    if context_only:
        ctx = build_diagnosis_context(
            result,
            filename=audio_path.name,
            user_notes=notes,
            locale=locale,
        )
        text = json.dumps(ctx, indent=2, ensure_ascii=False)
        if out is not None:
            out.write_text(text, "utf-8")
            print(f"Saved diagnosis context to {out}")
        else:
            print(text)
        return 0

    report = generate_vocal_diagnosis(
        result,
        filename=audio_path.name,
        model=model,
        user_notes=notes,
        locale=locale,
    )
    if debug:
        print("=== [DEBUG] SYSTEM INSTRUCTION ===")
        print(report.system_instruction)
        print("\n=== [DEBUG] USER PROMPT ===")
        print(report.user_prompt)
        print("\n=== DIAGNOSIS REPORT ===")
    if out is not None:
        out.write_text(report.report_markdown, "utf-8")
        print(f"Saved vocal diagnosis report ({report.model}) to {out}")
    else:
        print(report.report_markdown)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    locale = normalize_locale(args.lang) if args.lang else resolve_default_locale()

    if args.list_registers:
        print(format_register_table(locale=locale))
        return 0

    if args.list_sep_models:
        print(format_separation_models_table(locale=locale))
        return 0

    if args.command == "web":
        if args.debug:
            os.environ["VOCAL_ANALYZER_DEBUG"] = "1"
        uvicorn.run(
            "vocal_analyzer.web.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    if args.command == "analyze":
        sep_cfg = SeparationConfig(enabled=args.separate, model=args.sep_model)
        dn_cfg = DenoiseConfig(
            enabled=args.denoise,
            gate_threshold_db=args.gate_threshold,
            gate_attack_ms=args.gate_attack,
            gate_release_ms=args.gate_release,
        )
        return _cmd_analyze(
            args.audio_path,
            args.preset,
            args.json_out,
            dn_cfg,
            sep_cfg,
            locale=locale,
        )

    if args.command == "diagnose":
        sep_cfg = SeparationConfig(enabled=args.separate, model=args.sep_model)
        return _cmd_diagnose(
            args.audio_path,
            args.preset,
            args.model,
            args.notes,
            args.out,
            args.context_only,
            args.debug,
            sep_cfg,
            locale=locale,
        )

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
