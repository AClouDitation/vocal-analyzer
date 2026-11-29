"""End-to-end analysis pipeline combining audio loading, DSP, and classification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vocal_analyzer.audio import TARGET_SR, load_audio, load_audio_native, to_mono_resampled
from vocal_analyzer.calibration import VocalCalibration, estimate_vocal_calibration
from vocal_analyzer.classifier import (
    ClassifierParams,
    FramePrediction,
    RegisterSegment,
    classify_frames,
    summarize_distribution,
)
from vocal_analyzer.denoise import DenoiseConfig, DenoiseStats, preprocess_audio
from vocal_analyzer.features import FeatureConfig, FrameFeatures, extract_features
from vocal_analyzer.i18n import DEFAULT_LOCALE, t
from vocal_analyzer.separation import SeparationConfig, SeparationStats, separate_vocals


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
    separation_config: SeparationConfig | None = None
    separation_stats: SeparationStats | None = None
    denoise_config: DenoiseConfig | None = None
    denoise_stats: DenoiseStats | None = None
    gate_envelope: list[float] | None = None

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
            "separation_config": (
                self.separation_config.to_dict() if self.separation_config is not None else None
            ),
            "separation_stats": (
                self.separation_stats.to_dict() if self.separation_stats is not None else None
            ),
            "denoise_config": (
                self.denoise_config.to_dict() if self.denoise_config is not None else None
            ),
            "denoise_stats": (
                self.denoise_stats.to_dict() if self.denoise_stats is not None else None
            ),
            "gate_envelope": self.gate_envelope or [],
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
    denoise_config: DenoiseConfig | None = None,
    separation_config: SeparationConfig | None = None,
    locale: str = DEFAULT_LOCALE,
) -> AnalysisResult:
    """Run optional vocal separation, denoise/gate, full DSP extraction, and classification."""
    feat_cfg = feature_config or FeatureConfig(sr=sr)
    cls_params = params or ClassifierParams(hop_ms=1000.0 * feat_cfg.hop_size / feat_cfg.sr)
    cls_params.hop_ms = 1000.0 * feat_cfg.hop_size / feat_cfg.sr

    sep_cfg = (
        separation_config if separation_config is not None else SeparationConfig(enabled=False)
    )
    sep_out = separate_vocals(
        audio,
        sr=sr,
        config=sep_cfg,
        progress_cb=(
            (lambda frac, st: progress_cb(0.01 + 0.34 * frac, st))
            if (sep_cfg.enabled and progress_cb is not None)
            else None
        ),
        locale=locale,
    )
    vocal_mono, _ = to_mono_resampled(sep_out.audio, sr=sr, target_sr=sr)
    base_offset = 0.36 if sep_cfg.enabled else 0.0
    rem_scale = 1.0 - base_offset

    dn_cfg = denoise_config if denoise_config is not None else DenoiseConfig(enabled=False)
    if dn_cfg.enabled and progress_cb is not None:
        progress_cb(
            base_offset + 0.03 * rem_scale,
            t("progress.denoiseGate", locale),
        )
    dn_out = preprocess_audio(vocal_mono, sr=sr, config=dn_cfg)
    work_audio = dn_out.audio

    def _feat_cb(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(base_offset + (0.08 + 0.74 * frac) * rem_scale, stage)

    frames = extract_features(
        work_audio,
        feat_cfg,
        progress_cb=_feat_cb if progress_cb else None,
        locale=locale,
    )

    if progress_cb is not None:
        progress_cb(base_offset + 0.84 * rem_scale, t("progress.calibrate", locale))
    calibration = estimate_vocal_calibration(frames, base_params=cls_params, locale=locale)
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
        progress_cb(base_offset + 0.89 * rem_scale, t("progress.classify", locale))
    predictions, segments = classify_frames(frames, cls_params)
    distribution = summarize_distribution(segments)

    if progress_cb is not None:
        progress_cb(base_offset + 0.95 * rem_scale, t("progress.waveform", locale))
    peaks = compute_waveform_peaks(work_audio)

    if progress_cb is not None:
        progress_cb(1.0, t("progress.done", locale))

    return AnalysisResult(
        duration_s=work_audio.size / float(sr),
        sample_rate=sr,
        waveform_peaks=peaks,
        frames=frames,
        predictions=predictions,
        segments=segments,
        distribution_pct=distribution,
        params=cls_params,
        calibration=calibration,
        separation_config=sep_cfg,
        separation_stats=sep_out.stats,
        denoise_config=dn_cfg,
        denoise_stats=dn_out.stats,
        gate_envelope=dn_out.gate_envelope,
    )


def analyze_audio(
    source: Path | str | bytes,
    params: ClassifierParams | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    auto_calibrate: bool = False,
    denoise_config: DenoiseConfig | None = None,
    separation_config: SeparationConfig | None = None,
    locale: str = DEFAULT_LOCALE,
) -> AnalysisResult:
    """Load audio from path or bytes and run full vocal register analysis.

    When vocal separation is enabled, separation runs on the native sample-rate
    stereo mix for maximum quality, then downmixes/resamples the clean vocal stem
    to ``TARGET_SR`` for denoising and DSP analysis.
    """
    sep_cfg = (
        separation_config if separation_config is not None else SeparationConfig(enabled=False)
    )

    if sep_cfg.enabled:
        if progress_cb is not None:
            progress_cb(0.02, t("progress.decodeNative", locale))
        native_audio, native_sr = load_audio_native(source)
        sep_out = separate_vocals(
            native_audio,
            sr=native_sr,
            config=sep_cfg,
            progress_cb=(
                (lambda frac, st: progress_cb(0.05 + 0.45 * frac, st))
                if progress_cb is not None
                else None
            ),
            locale=locale,
        )
        audio, sr = to_mono_resampled(sep_out.audio, sr=native_sr, target_sr=TARGET_SR)

        def _inner_cb(frac: float, stage: str) -> None:
            if progress_cb is not None:
                progress_cb(0.52 + 0.48 * frac, stage)

        result = analyze_samples(
            audio,
            sr=sr,
            params=params,
            progress_cb=_inner_cb if progress_cb else None,
            auto_calibrate=auto_calibrate,
            denoise_config=denoise_config,
            separation_config=SeparationConfig(enabled=False),
            locale=locale,
        )
        result.separation_config = sep_cfg
        result.separation_stats = sep_out.stats
        return result

    if progress_cb is not None:
        progress_cb(0.02, t("progress.decodeResample", locale))
    audio, sr = load_audio(source, target_sr=TARGET_SR)

    def _inner_cb_direct(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(0.10 + 0.90 * frac, stage)

    return analyze_samples(
        audio,
        sr=sr,
        params=params,
        progress_cb=_inner_cb_direct if progress_cb else None,
        auto_calibrate=auto_calibrate,
        denoise_config=denoise_config,
        separation_config=sep_cfg,
        locale=locale,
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
        separation_config=result.separation_config,
        separation_stats=result.separation_stats,
        denoise_config=result.denoise_config,
        denoise_stats=result.denoise_stats,
        gate_envelope=result.gate_envelope,
    )
