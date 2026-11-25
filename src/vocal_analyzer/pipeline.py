"""End-to-end analysis pipeline combining audio loading, DSP, and classification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vocal_analyzer.audio import TARGET_SR, load_audio
from vocal_analyzer.calibration import VocalCalibration, estimate_vocal_calibration
from vocal_analyzer.classifier import (
    ClassifierParams,
    FramePrediction,
    RegisterSegment,
    classify_frames,
    summarize_distribution,
)
from vocal_analyzer.features import FeatureConfig, FrameFeatures, extract_features


@dataclass(slots=True)
class AnalysisResult:
    """Complete analysis payload suitable for CLI reporting and Web UI rendering."""

    duration_s: float
    sample_rate: int
    waveform_peaks: list[float]
    frames: list[FrameFeatures]
    predictions: list[FramePrediction]
    segments: list[RegisterSegment]
    distribution_pct: dict[str, float]
    params: ClassifierParams
    calibration: VocalCalibration | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "duration_s": round(self.duration_s, 3),
            "sample_rate": self.sample_rate,
            "waveform_peaks": self.waveform_peaks,
            "frames": [f.to_dict() for f in self.frames],
            "predictions": [p.to_dict() for p in self.predictions],
            "segments": [s.to_dict() for s in self.segments],
            "distribution_pct": self.distribution_pct,
            "params": self.params.to_dict(),
            "calibration": self.calibration.to_dict() if self.calibration is not None else None,
        }


def compute_waveform_peaks(audio: np.ndarray, num_bins: int = 400) -> list[float]:
    """Downsample waveform envelope into peak amplitude bins for canvas rendering."""
    if audio.size == 0:
        return []
    bins = min(num_bins, audio.size)
    chunks = np.array_split(np.abs(audio), bins)
    peak_max = float(np.max(np.abs(audio))) + 1e-12
    return [round(float(np.max(c)) / peak_max, 4) for c in chunks]


def analyze_samples(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    params: ClassifierParams | None = None,
    feature_config: FeatureConfig | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    auto_calibrate: bool = False,
) -> AnalysisResult:
    """Run full DSP extraction and register classification on mono float samples."""
    feat_cfg = feature_config or FeatureConfig(sr=sr)
    cls_params = params or ClassifierParams(hop_ms=1000.0 * feat_cfg.hop_size / feat_cfg.sr)
    cls_params.hop_ms = 1000.0 * feat_cfg.hop_size / feat_cfg.sr

    def _feat_cb(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(0.05 + 0.77 * frac, stage)

    frames = extract_features(audio, feat_cfg, progress_cb=_feat_cb if progress_cb else None)

    if progress_cb is not None:
        progress_cb(0.84, "自动估算个人换声点 P1 / P2 与基准 F3...")
    calibration = estimate_vocal_calibration(frames, base_params=cls_params)
    if auto_calibrate and calibration.confidence > 0.0:
        cls_params = ClassifierParams(
            passaggio_1_midi=calibration.passaggio_1_midi,
            passaggio_2_midi=calibration.passaggio_2_midi,
            larynx_neutral_f3_hz=calibration.larynx_neutral_f3_hz,
            h1_h2_chest_db=cls_params.h1_h2_chest_db,
            h1_h2_falsetto_db=cls_params.h1_h2_falsetto_db,
            hnr_breathy_db=cls_params.hnr_breathy_db,
            hnr_clean_db=cls_params.hnr_clean_db,
            cpp_breathy_db=cls_params.cpp_breathy_db,
            cpp_clean_db=cls_params.cpp_clean_db,
            weight_bias=cls_params.weight_bias,
            breathiness_bias=cls_params.breathiness_bias,
            smoothing_ms=cls_params.smoothing_ms,
            min_segment_ms=cls_params.min_segment_ms,
            hop_ms=cls_params.hop_ms,
        )

    if progress_cb is not None:
        progress_cb(0.89, "计算 6 声区分类与机能量表...")
    predictions, segments = classify_frames(frames, cls_params)
    distribution = summarize_distribution(segments)

    if progress_cb is not None:
        progress_cb(0.95, "生成波形包络与分段汇总...")
    peaks = compute_waveform_peaks(audio)

    if progress_cb is not None:
        progress_cb(1.0, "预处理完成")

    return AnalysisResult(
        duration_s=audio.size / float(sr),
        sample_rate=sr,
        waveform_peaks=peaks,
        frames=frames,
        predictions=predictions,
        segments=segments,
        distribution_pct=distribution,
        params=cls_params,
        calibration=calibration,
    )


def analyze_audio(
    source: Path | str | bytes,
    params: ClassifierParams | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    auto_calibrate: bool = False,
) -> AnalysisResult:
    """Load audio from path or bytes and run full vocal register analysis."""
    if progress_cb is not None:
        progress_cb(0.02, "解码并重采样音频...")
    audio, sr = load_audio(source, target_sr=TARGET_SR)

    def _inner_cb(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(0.10 + 0.90 * frac, stage)

    return analyze_samples(
        audio,
        sr=sr,
        params=params,
        progress_cb=_inner_cb if progress_cb else None,
        auto_calibrate=auto_calibrate,
    )


def reclassify_analysis(
    result: AnalysisResult,
    params: ClassifierParams,
) -> AnalysisResult:
    """Re-run classification with new parameters without recomputing DSP features."""
    params.hop_ms = result.params.hop_ms
    predictions, segments = classify_frames(result.frames, params)
    distribution = summarize_distribution(segments)
    return AnalysisResult(
        duration_s=result.duration_s,
        sample_rate=result.sample_rate,
        waveform_peaks=result.waveform_peaks,
        frames=result.frames,
        predictions=predictions,
        segments=segments,
        distribution_pct=distribution,
        params=params,
        calibration=result.calibration,
    )
