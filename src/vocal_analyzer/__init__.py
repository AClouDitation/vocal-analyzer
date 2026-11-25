"""Vocal Analyzer: singing register and voice quality analysis."""

from vocal_analyzer.calibration import VocalCalibration, estimate_vocal_calibration
from vocal_analyzer.classifier import VOICE_PRESETS, ClassifierParams
from vocal_analyzer.diagnosis import (
    DEFAULT_GEMINI_MODEL,
    DiagnosisReport,
    build_diagnosis_context,
    generate_vocal_diagnosis,
)
from vocal_analyzer.pipeline import AnalysisResult, analyze_audio, analyze_samples
from vocal_analyzer.registers import REGISTER_INFO, RegisterInfo, VocalRegister

__all__ = [
    "AnalysisResult",
    "ClassifierParams",
    "DEFAULT_GEMINI_MODEL",
    "DiagnosisReport",
    "REGISTER_INFO",
    "RegisterInfo",
    "VOICE_PRESETS",
    "VocalCalibration",
    "VocalRegister",
    "analyze_audio",
    "analyze_samples",
    "build_diagnosis_context",
    "estimate_vocal_calibration",
    "generate_vocal_diagnosis",
]
__version__ = "0.1.0"
