"""Vocal Analyzer: singing register and voice quality analysis."""

from vocal_analyzer.classifier import VOICE_PRESETS, ClassifierParams
from vocal_analyzer.pipeline import AnalysisResult, analyze_audio, analyze_samples
from vocal_analyzer.registers import REGISTER_INFO, RegisterInfo, VocalRegister

__all__ = [
    "AnalysisResult",
    "ClassifierParams",
    "REGISTER_INFO",
    "RegisterInfo",
    "VOICE_PRESETS",
    "VocalRegister",
    "analyze_audio",
    "analyze_samples",
]
__version__ = "0.1.0"
