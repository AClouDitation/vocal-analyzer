"""Vocal Analyzer: singing register and voice quality analysis."""

from vocal_analyzer.calibration import VocalCalibration, estimate_vocal_calibration
from vocal_analyzer.classifier import VOICE_PRESETS, ClassifierParams
from vocal_analyzer.denoise import DenoiseConfig, DenoiseStats, preprocess_audio
from vocal_analyzer.diagnosis import (
    DEFAULT_GEMINI_MODEL,
    DiagnosisReport,
    build_diagnosis_context,
    generate_vocal_diagnosis,
)
from vocal_analyzer.i18n import (
    DEFAULT_LOCALE,
    SUPPORTED_LOCALES,
    get_locale_bundle,
    normalize_locale,
    t,
)
from vocal_analyzer.pipeline import AnalysisResult, analyze_audio, analyze_samples
from vocal_analyzer.registers import REGISTER_INFO, RegisterInfo, VocalRegister
from vocal_analyzer.separation import (
    DEFAULT_SEPARATION_MODEL,
    SEPARATION_MODELS,
    SeparationConfig,
    SeparationStats,
    get_separation_runtime_info,
    separate_vocals,
)

__all__ = [
    "AnalysisResult",
    "ClassifierParams",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_LOCALE",
    "DEFAULT_SEPARATION_MODEL",
    "DenoiseConfig",
    "DenoiseStats",
    "DiagnosisReport",
    "REGISTER_INFO",
    "RegisterInfo",
    "SEPARATION_MODELS",
    "SUPPORTED_LOCALES",
    "SeparationConfig",
    "SeparationStats",
    "VOICE_PRESETS",
    "VocalCalibration",
    "VocalRegister",
    "analyze_audio",
    "analyze_samples",
    "build_diagnosis_context",
    "estimate_vocal_calibration",
    "generate_vocal_diagnosis",
    "get_locale_bundle",
    "get_separation_runtime_info",
    "normalize_locale",
    "preprocess_audio",
    "separate_vocals",
    "t",
]
__version__ = "0.1.0"
