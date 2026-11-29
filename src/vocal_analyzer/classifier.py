"""Interpretable, tunable 6-register vocal classifier and timeline segmenter."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from vocal_analyzer.features import FrameFeatures, midi_to_note
from vocal_analyzer.i18n import t
from vocal_analyzer.registers import VocalRegister

REGISTERS_ORDER: tuple[VocalRegister, ...] = (
    VocalRegister.CHEST,
    VocalRegister.STRONG_MIX,
    VocalRegister.BALANCED_MIX,
    VocalRegister.LIGHT_MIX,
    VocalRegister.HEAD,
    VocalRegister.FALSETTO,
)

VOICE_PRESETS: dict[str, dict[str, float]] = {
    "male": {
        "passaggio_1_midi": 64.0,
        "passaggio_2_midi": 69.0,
        "larynx_neutral_f3_hz": 2600.0,
    },  # E4 - A4
    "female": {
        "passaggio_1_midi": 69.0,
        "passaggio_2_midi": 74.0,
        "larynx_neutral_f3_hz": 2900.0,
    },  # A4 - D5
    "low_male": {
        "passaggio_1_midi": 60.0,
        "passaggio_2_midi": 65.0,
        "larynx_neutral_f3_hz": 2480.0,
    },  # C4 - F4
    "high_female": {
        "passaggio_1_midi": 71.0,
        "passaggio_2_midi": 76.0,
        "larynx_neutral_f3_hz": 3050.0,
    },  # B4 - E5
}

EDGE_SCALE_LEVELS: tuple[dict[str, object], ...] = (
    {
        "id": "L1",
        "zh_name": t("edge.L1.name", "zh-CN"),
        "en_name": t("edge.L1.name", "en-US"),
        "min_pct": 0,
        "max_pct": 25,
        "color": "#ef4444",
        "desc": t("edge.L1.desc", "en-US"),
    },
    {
        "id": "L2",
        "zh_name": t("edge.L2.name", "zh-CN"),
        "en_name": t("edge.L2.name", "en-US"),
        "min_pct": 25,
        "max_pct": 45,
        "color": "#f97316",
        "desc": t("edge.L2.desc", "en-US"),
    },
    {
        "id": "L3",
        "zh_name": t("edge.L3.name", "zh-CN"),
        "en_name": t("edge.L3.name", "en-US"),
        "min_pct": 45,
        "max_pct": 65,
        "color": "#eab308",
        "desc": t("edge.L3.desc", "en-US"),
    },
    {
        "id": "L4",
        "zh_name": t("edge.L4.name", "zh-CN"),
        "en_name": t("edge.L4.name", "en-US"),
        "min_pct": 65,
        "max_pct": 82,
        "color": "#14b8a6",
        "desc": t("edge.L4.desc", "en-US"),
    },
    {
        "id": "L5",
        "zh_name": t("edge.L5.name", "zh-CN"),
        "en_name": t("edge.L5.name", "en-US"),
        "min_pct": 82,
        "max_pct": 100,
        "color": "#06b6d4",
        "desc": t("edge.L5.desc", "en-US"),
    },
)


def classify_edge_level(edge_degree: float, breathiness: float) -> str:
    """Return scale level id ('L1'..'L5' or 'AIRY' when glottal closure is too open)."""
    if breathiness >= 0.55:
        return "AIRY"
    pct = edge_degree * 100.0
    if pct < 25.0:
        return "L1"
    if pct < 45.0:
        return "L2"
    if pct < 65.0:
        return "L3"
    if pct < 82.0:
        return "L4"
    return "L5"


LARYNX_SCALE_LEVELS: tuple[dict[str, object], ...] = (
    {
        "id": "LOW",
        "zh_name": t("larynx.LOW.name", "zh-CN"),
        "en_name": t("larynx.LOW.name", "en-US"),
        "color": "#38bdf8",
    },
    {
        "id": "NEUTRAL",
        "zh_name": t("larynx.NEUTRAL.name", "zh-CN"),
        "en_name": t("larynx.NEUTRAL.name", "en-US"),
        "color": "#22c55e",
    },
    {
        "id": "HIGH",
        "zh_name": t("larynx.HIGH.name", "zh-CN"),
        "en_name": t("larynx.HIGH.name", "en-US"),
        "color": "#f97316",
    },
)

TWANG_SCALE_LEVELS: tuple[dict[str, object], ...] = (
    {
        "id": "NONE",
        "zh_name": t("twang.NONE.name", "zh-CN"),
        "en_name": t("twang.NONE.name", "en-US"),
        "color": "#64748b",
    },
    {
        "id": "LIGHT",
        "zh_name": t("twang.LIGHT.name", "zh-CN"),
        "en_name": t("twang.LIGHT.name", "en-US"),
        "color": "#eab308",
    },
    {
        "id": "MODERATE",
        "zh_name": t("twang.MODERATE.name", "zh-CN"),
        "en_name": t("twang.MODERATE.name", "en-US"),
        "color": "#f59e0b",
    },
    {
        "id": "STRONG",
        "zh_name": t("twang.STRONG.name", "zh-CN"),
        "en_name": t("twang.STRONG.name", "en-US"),
        "color": "#f97316",
    },
)

TENSION_SCALE_LEVELS: tuple[dict[str, object], ...] = (
    {
        "id": "RELAXED",
        "zh_name": t("tension.RELAXED.name", "zh-CN"),
        "en_name": t("tension.RELAXED.name", "en-US"),
        "color": "#38bdf8",
    },
    {
        "id": "BALANCED",
        "zh_name": t("tension.BALANCED.name", "zh-CN"),
        "en_name": t("tension.BALANCED.name", "en-US"),
        "color": "#22c55e",
    },
    {
        "id": "FIRM",
        "zh_name": t("tension.FIRM.name", "zh-CN"),
        "en_name": t("tension.FIRM.name", "en-US"),
        "color": "#eab308",
    },
    {
        "id": "PRESSED",
        "zh_name": t("tension.PRESSED.name", "zh-CN"),
        "en_name": t("tension.PRESSED.name", "en-US"),
        "color": "#ef4444",
    },
)


def classify_larynx_level(larynx_height: float) -> str:
    if larynx_height <= -0.28:
        return "LOW"
    if larynx_height >= 0.28:
        return "HIGH"
    return "NEUTRAL"


def classify_twang_level(twang_degree: float) -> str:
    pct = twang_degree * 100.0
    if pct < 25.0:
        return "NONE"
    if pct < 50.0:
        return "LIGHT"
    if pct < 75.0:
        return "MODERATE"
    return "STRONG"


def classify_tension_level(tension_degree: float) -> str:
    pct = tension_degree * 100.0
    if pct < 30.0:
        return "RELAXED"
    if pct < 60.0:
        return "BALANCED"
    if pct < 80.0:
        return "FIRM"
    return "PRESSED"


@dataclass(slots=True)
class ClassifierParams:
    """User-tunable thresholds & vocal range parameters for debugging."""

    passaggio_1_midi: float = 64.0  # First passaggio (e.g., E4 for male)
    passaggio_2_midi: float = 69.0  # Second passaggio (e.g., A4 for male)
    larynx_neutral_f3_hz: float = 2600.0  # Neutral vocal tract F3 baseline
    h1_h2_chest_db: float = 1.0
    h1_h2_falsetto_db: float = 16.0
    hnr_breathy_db: float = 9.0
    hnr_clean_db: float = 21.0
    cpp_breathy_db: float = 8.0
    cpp_clean_db: float = 18.0
    weight_bias: float = 0.0
    breathiness_bias: float = 0.0
    smoothing_ms: float = 140.0
    min_segment_ms: float = 160.0
    hop_ms: float = 20.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_preset(cls, preset: str) -> ClassifierParams:
        if preset not in VOICE_PRESETS:
            raise ValueError(f"Unknown voice preset: {preset}")
        vals = VOICE_PRESETS[preset]
        return cls(
            passaggio_1_midi=vals["passaggio_1_midi"],
            passaggio_2_midi=vals["passaggio_2_midi"],
            larynx_neutral_f3_hz=vals["larynx_neutral_f3_hz"],
        )


@dataclass(slots=True)
class FramePrediction:
    """Per-frame classification output paired with interpretable dimensions."""

    time_s: float
    voiced: bool
    register: str | None
    confidence: float
    weight: float | None
    breathiness: float | None
    pitch_zone: float | None
    edge_degree: float | None
    edge_level: str | None
    thinness: float | None
    closure: float | None
    core_focus: float | None
    larynx_height: float | None
    larynx_level: str | None
    twang_degree: float | None
    twang_level: str | None
    tension_degree: float | None
    tension_level: str | None
    probs: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class RegisterSegment:
    """Contiguous time segment assigned to a single vocal register."""

    start_s: float
    end_s: float
    duration_s: float
    register: str
    confidence: float
    avg_f0_hz: float
    avg_midi: float
    avg_note: str
    avg_weight: float
    avg_breathiness: float
    avg_edge_degree: float
    edge_level: str
    avg_larynx_height: float
    larynx_level: str
    avg_twang_degree: float
    twang_level: str
    avg_tension_degree: float
    tension_level: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _plateau_dist(value: float, low: float, high: float) -> float:
    """Zero inside [low, high], linear distance outside."""
    if value < low:
        return low - value
    if value > high:
        return value - high
    return 0.0


def compute_vocal_axes(
    frame: FrameFeatures,
    params: ClassifierParams,
) -> tuple[float, float, float]:
    """Map raw acoustic features to (weight, breathiness, pitch_zone)."""
    # 1. Vocal Weight / Glottal Closure (0 = very thin/light, 1 = thick/chest-heavy)
    components_w: list[tuple[float, float]] = []

    if frame.h1_h2_db is not None:
        span = max(params.h1_h2_falsetto_db - params.h1_h2_chest_db, 2.0)
        w_h1h2 = 1.0 - _clip01((frame.h1_h2_db - params.h1_h2_chest_db) / span)
        components_w.append((0.32, w_h1h2))

    if frame.h1_a3_db is not None:
        w_h1a3 = 1.0 - _clip01((frame.h1_a3_db - 12.0) / 36.0)
        components_w.append((0.28, w_h1a3))

    if frame.spectral_slope_db_oct is not None:
        # Chest/strong mix ~ -4 to -8 dB/oct; light/falsetto ~ -14 to -22 dB/oct
        w_slope = 1.0 - _clip01((-frame.spectral_slope_db_oct - 4.5) / 14.5)
        components_w.append((0.26, w_slope))

    w_loud = _clip01((frame.rms_rel_db + 16.0) / 16.0)
    components_w.append((0.14, w_loud))

    total_wt = sum(wt for wt, _ in components_w) or 1.0
    weight = sum(wt * val for wt, val in components_w) / total_wt
    weight = _clip01(weight + params.weight_bias)

    # 2. Breathiness / Incomplete Adduction (0 = clean/ringing, 1 = airy/breathy)
    components_b: list[tuple[float, float]] = []
    if frame.hnr_db is not None:
        hnr_span = max(params.hnr_clean_db - params.hnr_breathy_db, 2.0)
        b_hnr = 1.0 - _clip01((frame.hnr_db - params.hnr_breathy_db) / hnr_span)
        components_b.append((0.40, b_hnr))

    if frame.cpp_db is not None:
        cpp_span = max(params.cpp_clean_db - params.cpp_breathy_db, 1.5)
        b_cpp = 1.0 - _clip01((frame.cpp_db - params.cpp_breathy_db) / cpp_span)
        components_b.append((0.30, b_cpp))

    b_aper = _clip01((frame.yin_aperiodicity - 0.03) / 0.22)
    components_b.append((0.15, b_aper))

    b_noise = _clip01((frame.noise_hf_ratio - 0.015) / 0.14)
    components_b.append((0.15, b_noise))

    total_bt = sum(wt for wt, _ in components_b) or 1.0
    breathiness = sum(wt * val for wt, val in components_b) / total_bt
    breathiness = _clip01(breathiness + params.breathiness_bias)

    # 3. Pitch zone normalized to [P1, P2] (0.0 = P1, 1.0 = P2)
    span_midi = max(params.passaggio_2_midi - params.passaggio_1_midi, 3.0)
    midi = frame.midi if frame.midi is not None else params.passaggio_1_midi
    pitch_zone = (midi - params.passaggio_1_midi) / span_midi

    return weight, breathiness, pitch_zone


def compute_edge_metrics(
    frame: FrameFeatures,
    weight: float,
    breathiness: float,
    pitch_zone: float,
) -> tuple[float, str, float, float, float]:
    """Compute vocal fold edge-vibration degree (0-1) and its 3 physical components.

    Effective edge vibration requires BOTH vocal-fold thinning (low weight) AND
    clean medial edge closure (low breathiness + concentrated 1.8-4.5 kHz core).
    Breathy falsetto is thin, but poor closure strongly suppresses effective edge score.
    """
    thinness = _clip01(1.0 - weight)
    closure = _clip01(1.0 - breathiness)
    core_focus = _clip01((frame.edge_core_db + 4.0) / 24.0)

    # Mild bonus for high-range CT stretching when clean & thin
    stretch_bonus = 0.08 * _clip01((pitch_zone - 0.5) / 1.5) * thinness
    raw_edge = (0.10 + 0.90 * thinness + stretch_bonus) * (0.76 + 0.24 * core_focus)
    closure_gate = closure**1.35
    edge_degree = _clip01(raw_edge * closure_gate)
    edge_level = classify_edge_level(edge_degree, breathiness)
    return edge_degree, edge_level, thinness, closure, core_focus


def compute_physiology_metrics(
    frame: FrameFeatures,
    weight: float,
    breathiness: float,
    pitch_zone: float,
    core_focus: float,
    params: ClassifierParams,
) -> tuple[float, str, float, str, float, str]:
    """Compute larynx height (-1..+1), pharyngeal twang (0..1), and vocal tension (0..1)."""
    # 1. Larynx Height (-1 = low/lengthened tract, 0 = neutral, +1 = high/shortened tract)
    # Uses F3 shift relative to preset baseline + F1/F2/F3 geometric mean + bright/warm balance.
    f3_ref = max(1800.0, params.larynx_neutral_f3_hz)
    larynx_parts: list[tuple[float, float]] = []

    if frame.f3_hz is not None:
        # ~+-450 Hz shift in F3 corresponds to strong low/high larynx movement
        f3_shift = float(np.clip((frame.f3_hz - f3_ref) / 480.0, -1.0, 1.0))
        larynx_parts.append((0.50, f3_shift))

    if frame.f1_hz is not None and frame.f2_hz is not None and frame.f3_hz is not None:
        # Neutral geometric mean ~ (550 * 1500 * f3_ref)^(1/3)
        geom = (frame.f1_hz * frame.f2_hz * frame.f3_hz) ** (1.0 / 3.0)
        geom_ref = (550.0 * 1500.0 * f3_ref) ** (1.0 / 3.0)
        geom_shift = float(np.clip((geom - geom_ref) / 260.0, -1.0, 1.0))
        larynx_parts.append((0.25, geom_shift))

    # Spectral bright-to-warm balance (compensated slightly for natural F0 rise)
    pitch_comp_db = 2.2 * float(np.clip(pitch_zone, -1.5, 2.0))
    bright_shifted = (frame.larynx_bright_db - (-6.0 + pitch_comp_db)) / 14.0
    bright_norm = float(np.clip(bright_shifted, -1.0, 1.0))
    larynx_parts.append((0.25, bright_norm))

    larynx_wt = sum(w for w, _ in larynx_parts) or 1.0
    larynx_height = float(np.clip(sum(w * v for w, v in larynx_parts) / larynx_wt, -1.0, 1.0))
    larynx_level = classify_larynx_level(larynx_height)

    # 2. Pharyngeal Resonance / Twang (0..1):
    # Energy concentration in 2.2-4.2 kHz relative to 0.1-1.8 kHz and 1.0-2.0 kHz valley,
    # gated by harmonic core focus so broadband breath hiss isn't counted as Twang.
    t_ratio = _clip01((frame.twang_ratio_db + 26.0) / 24.0)
    t_prom = _clip01((frame.twang_prominence_db + 4.0) / 26.0)
    t_a3 = (
        1.0 - _clip01((frame.h1_a3_db - 8.0) / 34.0)
        if frame.h1_a3_db is not None
        else t_ratio
    )
    clean_gate = (0.35 + 0.65 * core_focus) * (1.0 - 0.55 * breathiness)
    twang_degree = _clip01((0.40 * t_ratio + 0.35 * t_prom + 0.25 * t_a3) * clean_gate)
    twang_level = classify_twang_level(twang_degree)

    # 3. Vocal Fold Tension (0..1):
    # Combines medial compression (closed quotient / pressedness), CT pitch stretch,
    # intensity drive, and pressed-strain penalty when pulling heavy weight with high larynx.
    medial_comp = weight * (1.0 - 0.75 * breathiness)
    stretch_load = _clip01((pitch_zone + 0.8) / 2.6) * (0.35 + 0.65 * (1.0 - breathiness))
    loud_drive = _clip01((frame.rms_rel_db + 20.0) / 20.0)
    strain_factor = (
        _clip01(larynx_height)
        * _clip01((pitch_zone + 0.2) / 1.4)
        * weight
    )
    tension_degree = _clip01(
        0.42 * medial_comp
        + 0.26 * stretch_load
        + 0.18 * loud_drive
        + 0.22 * strain_factor
    )
    tension_level = classify_tension_level(tension_degree)

    return (
        larynx_height,
        larynx_level,
        twang_degree,
        twang_level,
        tension_degree,
        tension_level,
    )


def _score_registers(
    weight: float,
    breathiness: float,
    pitch_zone: float,
) -> np.ndarray:
    """Compute softmax probabilities over the 6 target vocal registers."""
    # Prototypes: (pitch_low, pitch_high, pitch_sigma, weight_c, weight_s, breath_c, breath_s)
    prototypes = (
        # CHEST: below/up to P1, heavy weight, clean closure
        (-10.0, -0.05, 0.35, 0.80, 0.24, 0.15, 0.28),
        # STRONG_MIX: in/above mix zone, high weight, firm closure
        (-0.05, 1.45, 0.45, 0.84, 0.19, 0.14, 0.22),
        # BALANCED_MIX: in/above mix zone, mid weight, clean-moderate closure
        (-0.10, 1.35, 0.50, 0.54, 0.17, 0.20, 0.23),
        # LIGHT_MIX: in mix zone (P1..P2), light weight, connected (clean to slightly airy)
        (-0.15, 1.05, 0.42, 0.28, 0.16, 0.18, 0.24),
        # HEAD: above P2, light M2 mechanism, very clean & ringing
        (1.10, 10.0, 0.28, 0.22, 0.20, 0.08, 0.18),
        # FALSETTO: above P1 (even mid-high), very light weight + strong breathiness
        (0.25, 10.0, 0.55, 0.14, 0.22, 0.78, 0.24),
    )

    logits = np.empty(len(prototypes), dtype=np.float64)
    for idx, (p_lo, p_hi, p_sig, w_c, w_sig, b_c, b_sig) in enumerate(prototypes):
        dp = _plateau_dist(pitch_zone, p_lo, p_hi) / p_sig
        dw = (weight - w_c) / w_sig
        db = (breathiness - b_c) / b_sig
        logits[idx] = -0.5 * (dp * dp + dw * dw + db * db)

    # Temperature-scaled softmax for crisp yet readable probabilities
    scaled = logits * 1.15
    scaled -= float(np.max(scaled))
    exps = np.exp(scaled)
    return exps / float(np.sum(exps))


def _smooth_voiced_probabilities(
    probs_matrix: np.ndarray,
    voiced_mask: np.ndarray,
    window_frames: int,
) -> np.ndarray:
    """Smooth probability curves independently inside contiguous voiced runs."""
    if window_frames <= 1 or probs_matrix.shape[0] == 0:
        return probs_matrix

    smoothed = probs_matrix.copy()
    n = probs_matrix.shape[0]
    half = window_frames // 2

    i = 0
    while i < n:
        if not voiced_mask[i]:
            i += 1
            continue
        j = i
        while j < n and voiced_mask[j]:
            j += 1
        run_len = j - i
        if run_len > 1:
            for k in range(i, j):
                lo = max(i, k - half)
                hi = min(j, k + half + 1)
                smoothed[k] = np.mean(probs_matrix[lo:hi], axis=0)
        i = j

    return smoothed


def classify_frames(
    frames: list[FrameFeatures],
    params: ClassifierParams | None = None,
) -> tuple[list[FramePrediction], list[RegisterSegment]]:
    """Classify extracted frames into registers and merge contiguous segments."""
    cfg = params or ClassifierParams()
    n = len(frames)
    if n == 0:
        return [], []

    n_cls = len(REGISTERS_ORDER)
    probs_matrix = np.zeros((n, n_cls), dtype=np.float64)
    voiced_mask = np.zeros(n, dtype=bool)
    axes: list[tuple[float, float, float] | None] = [None] * n
    edges: list[tuple[float, str, float, float, float] | None] = [None] * n
    phys: list[tuple[float, str, float, str, float, str] | None] = [None] * n

    for idx, frame in enumerate(frames):
        if not frame.voiced:
            continue
        voiced_mask[idx] = True
        weight, breathiness, pitch_zone = compute_vocal_axes(frame, cfg)
        axes[idx] = (weight, breathiness, pitch_zone)
        edge_tuple = compute_edge_metrics(frame, weight, breathiness, pitch_zone)
        edges[idx] = edge_tuple
        phys[idx] = compute_physiology_metrics(
            frame=frame,
            weight=weight,
            breathiness=breathiness,
            pitch_zone=pitch_zone,
            core_focus=edge_tuple[4],
            params=cfg,
        )
        probs_matrix[idx] = _score_registers(weight, breathiness, pitch_zone)

    win_frames = max(1, int(round(cfg.smoothing_ms / max(cfg.hop_ms, 1.0))))
    if win_frames % 2 == 0:
        win_frames += 1
    smoothed = _smooth_voiced_probabilities(probs_matrix, voiced_mask, win_frames)

    predictions: list[FramePrediction] = []
    for idx, frame in enumerate(frames):
        if (
            not voiced_mask[idx]
            or axes[idx] is None
            or edges[idx] is None
            or phys[idx] is None
        ):
            predictions.append(
                FramePrediction(
                    time_s=frame.time_s,
                    voiced=False,
                    register=None,
                    confidence=0.0,
                    weight=None,
                    breathiness=None,
                    pitch_zone=None,
                    edge_degree=None,
                    edge_level=None,
                    thinness=None,
                    closure=None,
                    core_focus=None,
                    larynx_height=None,
                    larynx_level=None,
                    twang_degree=None,
                    twang_level=None,
                    tension_degree=None,
                    tension_level=None,
                    probs={r.value: 0.0 for r in REGISTERS_ORDER},
                )
            )
            continue

        row = smoothed[idx]
        best_i = int(np.argmax(row))
        weight, breathiness, pitch_zone = axes[idx]
        edge_degree, edge_level, thinness, closure, core_focus = edges[idx]
        larynx_h, larynx_lvl, twang_d, twang_lvl, tension_d, tension_lvl = phys[idx]
        predictions.append(
            FramePrediction(
                time_s=frame.time_s,
                voiced=True,
                register=REGISTERS_ORDER[best_i].value,
                confidence=round(float(row[best_i]), 3),
                weight=round(weight, 3),
                breathiness=round(breathiness, 3),
                pitch_zone=round(pitch_zone, 3),
                edge_degree=round(edge_degree, 3),
                edge_level=edge_level,
                thinness=round(thinness, 3),
                closure=round(closure, 3),
                core_focus=round(core_focus, 3),
                larynx_height=round(larynx_h, 3),
                larynx_level=larynx_lvl,
                twang_degree=round(twang_d, 3),
                twang_level=twang_lvl,
                tension_degree=round(tension_d, 3),
                tension_level=tension_lvl,
                probs={
                    reg.value: round(float(row[c]), 3)
                    for c, reg in enumerate(REGISTERS_ORDER)
                },
            )
        )

    segments = _build_segments(frames, predictions, cfg)
    return predictions, segments


def _build_segments(
    frames: list[FrameFeatures],
    predictions: list[FramePrediction],
    params: ClassifierParams,
) -> list[RegisterSegment]:
    """Collapse frame-level predictions into clean contiguous register segments."""
    hop_s = params.hop_ms / 1000.0
    raw_runs: list[tuple[int, int, str]] = []
    n = len(predictions)

    i = 0
    while i < n:
        reg = predictions[i].register
        if reg is None:
            i += 1
            continue
        j = i + 1
        while j < n and predictions[j].register == reg:
            j += 1
        raw_runs.append((i, j, reg))
        i = j

    if not raw_runs:
        return []

    # Merge very short blips (< min_segment_ms) into adjacent voiced segments if close
    min_frames = max(1, int(round(params.min_segment_ms / max(params.hop_ms, 1.0))))
    merged: list[list[object]] = [[s, e, r] for s, e, r in raw_runs]

    changed = True
    while changed and len(merged) > 1:
        changed = False
        for idx, run in enumerate(merged):
            s, e, _ = int(run[0]), int(run[1]), str(run[2])
            if (e - s) >= min_frames:
                continue
            prev_gap = (s - int(merged[idx - 1][1])) if idx > 0 else 9999
            next_gap = (int(merged[idx + 1][0]) - e) if idx + 1 < len(merged) else 9999
            if min(prev_gap, next_gap) <= 4:
                if prev_gap <= next_gap:
                    merged[idx - 1][1] = e
                else:
                    merged[idx + 1][0] = s
                merged.pop(idx)
                changed = True
                break

    # Coalesce adjacent runs that now share the same register across tiny gaps (<= 2 frames)
    coalesced: list[tuple[int, int, str]] = []
    for run in merged:
        s, e, r = int(run[0]), int(run[1]), str(run[2])
        if coalesced and coalesced[-1][2] == r and (s - coalesced[-1][1]) <= 2:
            prev_s, _, _ = coalesced[-1]
            coalesced[-1] = (prev_s, e, r)
        else:
            coalesced.append((s, e, r))

    segments: list[RegisterSegment] = []
    for s, e, reg in coalesced:
        slice_frames = [frames[k] for k in range(s, e) if frames[k].voiced]
        slice_preds = [predictions[k] for k in range(s, e) if predictions[k].voiced]
        if not slice_frames or not slice_preds:
            continue

        start_s = max(0.0, frames[s].time_s - hop_s * 0.5)
        end_s = frames[e - 1].time_s + hop_s * 0.5
        avg_f0 = float(np.mean([f.f0_hz for f in slice_frames if f.f0_hz is not None]))
        avg_midi = float(np.mean([f.midi for f in slice_frames if f.midi is not None]))
        avg_weight = float(np.mean([p.weight for p in slice_preds if p.weight is not None]))
        avg_breath = float(
            np.mean([p.breathiness for p in slice_preds if p.breathiness is not None])
        )
        avg_edge = float(
            np.mean([p.edge_degree for p in slice_preds if p.edge_degree is not None])
        )
        avg_larynx = float(
            np.mean([p.larynx_height for p in slice_preds if p.larynx_height is not None])
        )
        avg_twang = float(
            np.mean([p.twang_degree for p in slice_preds if p.twang_degree is not None])
        )
        avg_tension = float(
            np.mean([p.tension_degree for p in slice_preds if p.tension_degree is not None])
        )
        avg_conf = float(np.mean([p.probs.get(reg, p.confidence) for p in slice_preds]))

        segments.append(
            RegisterSegment(
                start_s=round(start_s, 3),
                end_s=round(end_s, 3),
                duration_s=round(end_s - start_s, 3),
                register=reg,
                confidence=round(avg_conf, 3),
                avg_f0_hz=round(avg_f0, 1),
                avg_midi=round(avg_midi, 2),
                avg_note=midi_to_note(avg_midi),
                avg_weight=round(avg_weight, 3),
                avg_breathiness=round(avg_breath, 3),
                avg_edge_degree=round(avg_edge, 3),
                edge_level=classify_edge_level(avg_edge, avg_breath),
                avg_larynx_height=round(avg_larynx, 3),
                larynx_level=classify_larynx_level(avg_larynx),
                avg_twang_degree=round(avg_twang, 3),
                twang_level=classify_twang_level(avg_twang),
                avg_tension_degree=round(avg_tension, 3),
                tension_level=classify_tension_level(avg_tension),
            )
        )

    return segments


def summarize_distribution(segments: list[RegisterSegment]) -> dict[str, float]:
    """Percentage of voiced duration spent in each register."""
    totals = {r.value: 0.0 for r in REGISTERS_ORDER}
    total_dur = sum(seg.duration_s for seg in segments)
    if total_dur <= 0:
        return totals
    for seg in segments:
        totals[seg.register] = totals.get(seg.register, 0.0) + seg.duration_s
    return {k: round(100.0 * v / total_dur, 1) for k, v in totals.items()}
