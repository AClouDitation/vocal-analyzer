"""Automatic estimation of a singer's passaggi (P1, P2) and neutral F3 baseline.

Combines two complementary acoustic cues extracted during preprocessing:
1. Voice-type prior from vocal-tract length (median F3 on lower/mid voiced frames)
   and pitch tessitura (10th-percentile MIDI).
2. Observed acoustic register transition: where pitch-independent vocal weight
   transitions from thick chest-dominant phonation into mix and thin M2 phonation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from vocal_analyzer.classifier import ClassifierParams, compute_vocal_axes
from vocal_analyzer.features import FrameFeatures, midi_to_note
from vocal_analyzer.i18n import DEFAULT_LOCALE, normalize_locale
from vocal_analyzer.i18n import t as translate


@dataclass(slots=True)
class VocalCalibration:
    """Estimated personal vocal bridge (P1/P2) and vocal-tract F3 baseline."""

    passaggio_1_midi: float
    passaggio_2_midi: float
    passaggio_1_note: str
    passaggio_2_note: str
    larynx_neutral_f3_hz: float
    confidence: float
    voiced_frames: int
    pitch_range_semitones: float
    pitch_low_note: str | None
    pitch_high_note: str | None
    method: str  # "transition" | "tessitura_formant" | "fallback"
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _round_half(val: float) -> float:
    return round(val * 2.0) / 2.0


def _estimate_neutral_f3(frames: list[FrameFeatures], fallback_f3: float) -> tuple[float, bool]:
    """Estimate neutral vocal tract F3 (Hz), preferring clean low/mid frames with valid F1-F3."""
    clean_f3 = [
        f.f3_hz
        for f in frames
        if f.voiced
        and f.f1_hz is not None
        and f.f2_hz is not None
        and f.f3_hz is not None
        and 2100.0 <= f.f3_hz <= 3450.0
        and f.f0_hz is not None
        and f.f0_hz <= 380.0
    ]
    all_f3 = [
        f.f3_hz
        for f in frames
        if f.voiced and f.f3_hz is not None and 2100.0 <= f.f3_hz <= 3450.0
    ]
    sample = clean_f3 if len(clean_f3) >= 10 else all_f3
    if len(sample) < 5:
        return fallback_f3, False
    med = float(np.median(sample))
    clamped = float(np.clip(med, 2250.0, 3250.0))
    return round(clamped / 10.0) * 10.0, True


def estimate_vocal_calibration(
    frames: list[FrameFeatures],
    base_params: ClassifierParams | None = None,
    locale: str = DEFAULT_LOCALE,
) -> VocalCalibration:
    """Estimate singer-specific P1, P2, and neutral F3 directly from extracted frames."""
    canonical = normalize_locale(locale)
    ref = base_params or ClassifierParams()
    voiced = [f for f in frames if f.voiced and f.midi is not None]
    n_voiced = len(voiced)

    if n_voiced < 12:
        return VocalCalibration(
            passaggio_1_midi=ref.passaggio_1_midi,
            passaggio_2_midi=ref.passaggio_2_midi,
            passaggio_1_note=midi_to_note(ref.passaggio_1_midi),
            passaggio_2_note=midi_to_note(ref.passaggio_2_midi),
            larynx_neutral_f3_hz=ref.larynx_neutral_f3_hz,
            confidence=0.0,
            voiced_frames=n_voiced,
            pitch_range_semitones=0.0,
            pitch_low_note=None,
            pitch_high_note=None,
            method="fallback",
            reason=translate("calibration.reasonFallback", canonical),
        )

    midis = np.array([f.midi for f in voiced if f.midi is not None], dtype=np.float64)
    p05 = float(np.percentile(midis, 5))
    p50 = float(np.percentile(midis, 50))
    p95 = float(np.percentile(midis, 95))
    pitch_span = max(0.0, p95 - p05)
    low_note = midi_to_note(p05)
    high_note = midi_to_note(p95)

    # 1. Neutral vocal-tract F3 baseline
    est_f3, has_f3 = _estimate_neutral_f3(voiced, ref.larynx_neutral_f3_hz)

    # 2. Voice-type prior from vocal bottom (p05), melody center (p50), and vocal-tract F3.
    # Physiological guardrail: a voice singing resonant low notes down at C3-E3 (48-52)
    # cannot have a female soprano P1 at A4 (69); P1 sits at most ~14.5 semitones above p05.
    p1_from_low = float(np.clip(p05 + 11.5, 56.0, 72.0))
    p1_from_med = float(np.clip(p50 + 3.0, 56.0, 72.0))
    p1_tessitura = 0.55 * p1_from_low + 0.45 * p1_from_med
    p1_upper_guard = float(np.clip(p05 + 14.5, 62.0, 73.0))

    if has_f3:
        # Male average F3 ~ 2600 Hz -> E4 (64); Female F3 ~ 2900 Hz -> G#4/A4 (68.3)
        p1_f3 = float(np.clip(64.0 + (est_f3 - 2600.0) / 70.0, 58.0, 72.0))
        f3_w = 0.45 if pitch_span < 9.0 else 0.30
        p1_prior = (1.0 - f3_w) * p1_tessitura + f3_w * p1_f3
    else:
        p1_prior = p1_tessitura
    p1_prior = float(np.clip(p1_prior, 56.0, p1_upper_guard))
    p2_prior = p1_prior + 5.0

    # 3. Pitch-independent vocal weight & breathiness across the recording
    weights = np.empty(n_voiced, dtype=np.float64)
    breaths = np.empty(n_voiced, dtype=np.float64)
    for i, frame in enumerate(voiced):
        w, b, _ = compute_vocal_axes(frame, ref)
        weights[i] = w
        breaths[i] = b

    # Use non-extreme-breathy frames to detect chest -> mix -> head thinning transition
    clean_mask = breaths < 0.60
    heavy_midis = midis[(weights >= 0.62) & (breaths < 0.45)]
    mix_midis = midis[(weights >= 0.32) & (weights < 0.62) & (breaths < 0.50)]
    thin_clean_midis = midis[(weights < 0.38) & (breaths < 0.50)]
    thin_any_midis = midis[weights < 0.38]
    thin_midis = thin_clean_midis if thin_clean_midis.size >= 8 else thin_any_midis

    # Correlation between pitch and vocal weight (negative when voice thins on higher notes)
    corr = 0.0
    if np.sum(clean_mask) >= 15:
        cm = midis[clean_mask]
        cw = weights[clean_mask]
        if float(np.std(cm)) > 1.5 and float(np.std(cw)) > 0.05:
            corr = float(np.corrcoef(cm, cw)[0, 1])

    has_transition = (
        pitch_span >= 8.0
        and heavy_midis.size >= 8
        and (mix_midis.size >= 8 or thin_midis.size >= 8)
        and corr < -0.15
    )

    if has_transition:
        # Estimate observed mix-bridge center and width from the singer's own acoustic transition
        centers: list[tuple[float, float]] = []
        if mix_midis.size >= 8:
            centers.append((0.55, float(np.median(mix_midis))))
        if heavy_midis.size >= 8 and thin_midis.size >= 8:
            heavy_upper = float(np.percentile(heavy_midis, 82))
            thin_lower = float(np.percentile(thin_midis, 22))
            if thin_lower > heavy_upper - 3.0:
                centers.append((0.45, 0.5 * (heavy_upper + thin_lower)))

        # Also check smoothed semitone weight curve for downward 0.55 crossing
        lo_bin = int(np.floor(p05))
        hi_bin = int(np.ceil(p95))
        bin_m: list[float] = []
        bin_w: list[float] = []
        for m in range(lo_bin, hi_bin + 1):
            mask = clean_mask & (midis >= m - 0.75) & (midis <= m + 0.75)
            if int(np.sum(mask)) >= 3:
                bin_m.append(float(m))
                bin_w.append(float(np.median(weights[mask])))

        if len(bin_m) >= 4:
            for k in range(len(bin_m) - 1):
                if bin_w[k] >= 0.58 and bin_w[k + 1] <= 0.52:
                    t = (0.55 - bin_w[k]) / (bin_w[k + 1] - bin_w[k] - 1e-9)
                    cross_m = bin_m[k] + float(np.clip(t, 0.0, 1.0)) * (bin_m[k + 1] - bin_m[k])
                    centers.append((0.35, cross_m))
                    break

        if centers:
            w_sum = sum(w for w, _ in centers)
            center_obs = sum(w * val for w, val in centers) / w_sum
        else:
            center_obs = p1_prior + 2.5

        # Keep observed center within physiological proximity of voice-type prior (+/- 4.5 st)
        # so belting heavy weight up to P2 (e.g., G4/A4 for male) doesn't mistake P2 for P1.
        center_obs = float(
            np.clip(center_obs, p1_prior - 1.5, min(p1_prior + 5.0, p1_upper_guard + 2.5))
        )

        # Bridge span typically 4.5 - 6.0 semitones (major 3rd to tritone)
        span_obs = 5.0
        if heavy_midis.size >= 8 and thin_midis.size >= 8:
            raw_span = float(np.percentile(thin_midis, 30) - np.percentile(heavy_midis, 75))
            if 3.0 <= raw_span <= 8.0:
                span_obs = float(np.clip(0.5 * 5.0 + 0.5 * raw_span, 4.0, 6.5))

        p1_obs = min(center_obs - 0.5 * span_obs, p1_upper_guard)
        p2_obs = p1_obs + span_obs

        # Confidence scales with pitch span, sample count, and correlation strength
        c_span = float(np.clip((pitch_span - 6.0) / 14.0, 0.0, 1.0))
        c_count = float(np.clip((n_voiced - 20.0) / 180.0, 0.0, 1.0))
        c_corr = float(np.clip((-corr - 0.15) / 0.55, 0.0, 1.0))
        raw_conf = 0.35 + 0.28 * c_span + 0.17 * c_count + 0.20 * c_corr
        confidence = float(np.clip(raw_conf, 0.4, 0.96))

        ev_w = 0.78 * confidence
        p1_est = (1.0 - ev_w) * p1_prior + ev_w * p1_obs
        p2_est = (1.0 - ev_w) * p2_prior + ev_w * p2_obs
        method = "transition"
        reason = translate(
            "calibration.reasonTransition",
            canonical,
            low=low_note,
            high=high_note,
            span=f"{pitch_span:.1f}",
            f3=f"{est_f3:.0f}",
        )
    else:
        # Narrow range or single-register clip: use tessitura + F3 vocal tract prior
        p1_est = p1_prior
        p2_est = p2_prior
        c_span = float(np.clip(pitch_span / 16.0, 0.0, 1.0))
        c_f3 = 0.25 if has_f3 else 0.05
        confidence = float(np.clip(0.20 + 0.22 * c_span + c_f3, 0.20, 0.58))
        method = "tessitura_formant"
        reason = translate(
            "calibration.reasonTessitura",
            canonical,
            low=low_note,
            high=high_note,
            span=f"{pitch_span:.1f}",
            f3=f"{est_f3:.0f}",
        )

    p1_final = _round_half(float(np.clip(p1_est, 52.0, p1_upper_guard)))
    span_final = _round_half(float(np.clip(p2_est - p1_est, 4.0, 6.5)))
    p2_final = _round_half(float(np.clip(p1_final + span_final, p1_final + 4.0, 82.0)))

    return VocalCalibration(
        passaggio_1_midi=p1_final,
        passaggio_2_midi=p2_final,
        passaggio_1_note=midi_to_note(p1_final),
        passaggio_2_note=midi_to_note(p2_final),
        larynx_neutral_f3_hz=est_f3,
        confidence=round(confidence, 2),
        voiced_frames=n_voiced,
        pitch_range_semitones=round(pitch_span, 1),
        pitch_low_note=low_note,
        pitch_high_note=high_note,
        method=method,
        reason=reason,
    )
