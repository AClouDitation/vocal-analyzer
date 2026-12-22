"""AI vocal source separation (BS-RoFormer, Mel-Band RoFormer, MDX-Net, HTDemucs).

Extracts a clean vocal stem from mixed/accompanied tracks BEFORE denoising and
acoustic DSP feature extraction. Uses ``audio-separator`` with automatic GPU
acceleration (CUDA + fp16 autocast) and bundles an automatic ``ffmpeg`` shim via
``imageio-ffmpeg`` so zero manual system installation is required on Windows.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from vocal_analyzer.i18n import DEFAULT_LOCALE, normalize_locale, t

logger = logging.getLogger("uvicorn.error")

DEFAULT_SEPARATION_MODEL = "bs_roformer_1297"


@dataclass(frozen=True, slots=True)
class SeparationModelSpec:
    """Metadata for a curated vocal separation model supported by audio-separator."""

    id: str
    filename: str
    label: str
    arch: str
    description: str
    vocal_stem: str = "Vocals"

    def to_dict(self, *, cached: bool = False) -> dict[str, object]:
        return {
            "id": self.id,
            "filename": self.filename,
            "label": self.label,
            "arch": self.arch,
            "description": self.description,
            "cached": cached,
        }


SEPARATION_MODELS: tuple[SeparationModelSpec, ...] = (
    SeparationModelSpec(
        id="bs_roformer_1297",
        filename="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        label="BS-RoFormer 1297 (Flagship Vocals · Default)",
        arch="MDXC / BS-RoFormer",
        description="SDR 12.97 flagship vocal separator; cleanest isolation from piano or mixes.",
    ),
    SeparationModelSpec(
        id="mel_roformer_1143",
        filename="model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
        label="Mel-Band RoFormer 1143 (Natural Timbre)",
        arch="MDXC / Mel-RoFormer",
        description="Mel-scale RoFormer preserving upper harmonics and breath timbre cleanly.",
    ),
    SeparationModelSpec(
        id="mel_roformer_karaoke",
        filename="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        label="Mel-Band RoFormer Karaoke (Lead Vocal Only)",
        arch="MDXC / Mel-RoFormer Karaoke",
        description="Trained for lead vocal extraction, stripping instruments and harmonies.",
    ),
    SeparationModelSpec(
        id="mdx_voc_ft",
        filename="UVR-MDX-NET-Voc_FT.onnx",
        label="UVR-MDX-NET Voc FT (Lightweight ONNX · Fast)",
        arch="MDX-Net ONNX",
        description="Compact, fast ONNX separator suitable for quick GPU or CPU inference.",
    ),
    SeparationModelSpec(
        id="htdemucs_ft",
        filename="htdemucs_ft.yaml",
        label="HTDemucs v4 Fine-Tuned (Meta Hybrid)",
        arch="Demucs v4",
        description="Meta 4-stem hybrid Transformer model with strong stability on dense mixes.",
    ),
)

SEPARATION_MODEL_MAP: dict[str, SeparationModelSpec] = {m.id: m for m in SEPARATION_MODELS}


def resolve_model_spec(model_id_or_filename: str) -> SeparationModelSpec:
    """Resolve a short model ID or exact filename to a ``SeparationModelSpec``."""
    key = (model_id_or_filename or "").strip()
    if key in SEPARATION_MODEL_MAP:
        return SEPARATION_MODEL_MAP[key]
    for spec in SEPARATION_MODELS:
        if spec.filename == key:
            return spec
    if key:
        return SeparationModelSpec(
            id=key,
            filename=key,
            label=f"Custom ({key})",
            arch="Custom",
            description="User-specified audio-separator model file.",
        )
    return SEPARATION_MODEL_MAP[DEFAULT_SEPARATION_MODEL]


@dataclass(slots=True)
class SeparationConfig:
    """Configuration for AI vocal separation prior to denoising and DSP extraction."""

    enabled: bool = True
    model: str = DEFAULT_SEPARATION_MODEL
    use_autocast: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class SeparationStats:
    """Diagnostic summary of vocal source separation."""

    enabled: bool
    model_id: str
    model_filename: str
    model_label: str
    device: str
    elapsed_s: float
    vocal_rms_db: float
    removed_energy_pct: float
    input_channels: int
    sample_rate: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class SeparationOutput:
    """Separated vocal audio (mono or stereo at input SR) plus diagnostics."""

    audio: np.ndarray
    sample_rate: int
    stats: SeparationStats


def get_model_cache_dir() -> Path:
    """Return persistent directory where downloaded vocal separation models are stored."""
    env_dir = os.getenv("VOCAL_ANALYZER_MODEL_DIR", "").strip()
    if env_dir:
        path = Path(env_dir)
    else:
        try:
            from platformdirs import user_cache_dir

            path = Path(user_cache_dir("vocal-analyzer")) / "models"
        except Exception:
            path = Path.home() / ".cache" / "vocal-analyzer" / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _ensure_ffmpeg_on_path() -> str | None:
    """Ensure an ``ffmpeg`` binary is discoverable on PATH using imageio-ffmpeg if needed."""
    existing = shutil.which("ffmpeg")
    if existing:
        return existing
    try:
        import imageio_ffmpeg

        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if not src.exists():
            return None
        bin_dir = get_model_cache_dir().parent / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        dst = bin_dir / exe_name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        current_path = os.environ.get("PATH", "")
        if str(bin_dir) not in current_path.split(os.pathsep):
            os.environ["PATH"] = str(bin_dir) + os.pathsep + current_path
        return str(dst)
    except Exception as exc:
        logger.warning("[separation] could not provision bundled ffmpeg: %s", exc)
        return None


def _is_model_cached(model_dir: Path, filename: str) -> bool:
    if (model_dir / filename).exists():
        return True
    stem = Path(filename).stem
    return any(model_dir.glob(f"{stem}*"))


def get_remote_separation_space() -> str | None:
    """Return configured Hugging Face ZeroGPU Gradio Space ID/URL, if any."""
    val = os.getenv("VOCAL_ANALYZER_SEPARATION_SPACE", "").strip()
    return val or None


def detect_compute_device(locale: str = DEFAULT_LOCALE) -> dict[str, object]:
    """Detect remote ZeroGPU Space or local PyTorch CUDA/MPS/CPU compute device."""
    remote_space = get_remote_separation_space()
    if remote_space:
        return {
            "device": "HF ZeroGPU (Remote)",
            "cuda_available": True,
            "gpu_name": f"HF ZeroGPU ({remote_space})",
            "torch_version": None,
        }
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return {
                "device": f"CUDA · {gpu_name}",
                "cuda_available": True,
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
            }
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {
                "device": "Apple MPS",
                "cuda_available": False,
                "gpu_name": "Apple Silicon MPS",
                "torch_version": torch.__version__,
            }
        return {
            "device": "CPU",
            "cuda_available": False,
            "gpu_name": None,
            "torch_version": torch.__version__,
        }
    except Exception:
        return {
            "device": t("separation.deviceNoTorch", locale),
            "cuda_available": False,
            "gpu_name": None,
            "torch_version": None,
        }


def is_separator_available() -> bool:
    """Return True if remote ZeroGPU Space or local ``audio-separator`` is available."""
    if get_remote_separation_space():
        try:
            import importlib.util

            return importlib.util.find_spec("gradio_client") is not None
        except Exception:
            return False
    try:
        import importlib.util

        return importlib.util.find_spec("audio_separator") is not None
    except Exception:
        return False


def get_separation_runtime_info(locale: str = DEFAULT_LOCALE) -> dict[str, object]:
    """Summary of available models, local cache state, and compute device for UI/CLI."""
    canonical = normalize_locale(locale)
    remote_space = get_remote_separation_space()
    model_dir = get_model_cache_dir()
    dev = detect_compute_device(canonical)
    localized_models = []
    for m in SEPARATION_MODELS:
        is_cached = True if remote_space else _is_model_cached(model_dir, m.filename)
        d = m.to_dict(cached=is_cached)
        lbl = t(f"separation.models.{m.id}.label", canonical)
        desc = t(f"separation.models.{m.id}.desc", canonical)
        if not lbl.startswith("separation.models."):
            d["label"] = lbl
        if not desc.startswith("separation.models."):
            d["description"] = desc
        localized_models.append(d)
    return {
        "available": is_separator_available(),
        "remote_space": remote_space,
        "default_model": DEFAULT_SEPARATION_MODEL,
        "device": dev["device"],
        "cuda_available": dev["cuda_available"],
        "gpu_name": dev["gpu_name"],
        "model_dir": str(model_dir),
        "models": localized_models,
    }


def _rms_db(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -96.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2) + 1e-12))
    return round(float(np.clip(20.0 * math.log10(max(rms, 1e-6)), -96.0, 0.0)), 1)


def _match_length(ref: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Ensure separated audio matches the original sample count cleanly."""
    target_n = ref.shape[0]
    if out.shape[0] > target_n:
        return out[:target_n]
    if out.shape[0] < target_n:
        pad = target_n - out.shape[0]
        if out.ndim == 2:
            return np.pad(out, ((0, pad), (0, 0)))
        return np.pad(out, (0, pad))
    return out


# Process-wide cached Separator instance so GPU model weights stay warm across requests
_SEP_LOCK = threading.Lock()
_CACHED_SEPARATOR: Any = None
_CACHED_MODEL_KEY: tuple[str, bool] | None = None


def _get_or_load_separator(
    model_filename: str,
    *,
    output_dir: Path,
    use_autocast: bool,
    vocal_stem: str = "Vocals",
) -> Any:
    """Load or reuse an ``audio_separator.separator.Separator`` for ``model_filename``."""
    global _CACHED_SEPARATOR, _CACHED_MODEL_KEY

    _ensure_ffmpeg_on_path()
    try:
        from audio_separator.separator import Separator
    except ImportError as exc:
        raise RuntimeError(t("separation.errMissingLib", DEFAULT_LOCALE)) from exc

    model_dir = get_model_cache_dir()
    key = (model_filename, bool(use_autocast))

    if _CACHED_SEPARATOR is not None and _CACHED_MODEL_KEY == key:
        _CACHED_SEPARATOR.output_dir = str(output_dir)
        _CACHED_SEPARATOR.output_single_stem = vocal_stem
        if getattr(_CACHED_SEPARATOR, "model_instance", None) is not None:
            _CACHED_SEPARATOR.model_instance.output_dir = str(output_dir)
            _CACHED_SEPARATOR.model_instance.output_single_stem = vocal_stem
        return _CACHED_SEPARATOR

    sep = Separator(
        log_level=logging.WARNING,
        model_file_dir=str(model_dir),
        output_dir=str(output_dir),
        output_format="WAV",
        output_single_stem=vocal_stem,
        use_soundfile=True,
        use_autocast=use_autocast,
        normalization_threshold=0.9,
    )
    sep.load_model(model_filename=model_filename)
    _CACHED_SEPARATOR = sep
    _CACHED_MODEL_KEY = key
    return sep


def _pick_vocal_output_file(output_files: list[str], output_dir: Path) -> Path:
    """Locate the separated vocal stem WAV from audio-separator's return list."""
    resolved: list[Path] = []
    for raw_p in output_files:
        p = Path(raw_p)
        if not p.is_absolute():
            p = output_dir / p
        if p.exists():
            resolved.append(p)
    if not resolved:
        resolved = sorted(output_dir.glob("*.wav"))
    if not resolved:
        raise RuntimeError(t("separation.errNoOutput", DEFAULT_LOCALE))
    for p in resolved:
        if "vocal" in p.name.lower():
            return p
    return resolved[0]


def _localized_model_label(spec: SeparationModelSpec, locale: str) -> str:
    key = f"separation.models.{spec.id}.label"
    val = t(key, locale)
    return val if val != key else spec.label


def _align_separated_audio(
    audio: np.ndarray,
    sr: int,
    vocal_data: np.ndarray,
    out_sr: int,
) -> np.ndarray:
    """Resample and channel-align separated vocal audio to match the input array."""
    if out_sr != sr:
        from scipy import signal

        gcd = math.gcd(int(out_sr), int(sr))
        up = int(sr) // gcd
        down = int(out_sr) // gcd
        vocal_data = signal.resample_poly(vocal_data, up, down, axis=0).astype(np.float32)

    if audio.ndim == 1:
        mono = np.mean(vocal_data, axis=1, dtype=np.float32)
        return _match_length(audio, mono)

    if vocal_data.shape[1] != audio.shape[1]:
        mono = np.mean(vocal_data, axis=1, dtype=np.float32)
        vocal_data = np.repeat(mono[:, None], audio.shape[1], axis=1)
    return _match_length(audio, vocal_data).astype(np.float32)


def _run_remote_gradio_backend(
    audio: np.ndarray,
    sr: int,
    spec: SeparationModelSpec,
    progress_cb: Callable[[float, str], None] | None = None,
    locale: str = DEFAULT_LOCALE,
) -> np.ndarray:
    """Delegate vocal separation to a remote Hugging Face ZeroGPU Gradio Space."""
    space_id = get_remote_separation_space()
    if not space_id:
        raise RuntimeError("VOCAL_ANALYZER_SEPARATION_SPACE is not configured.")
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:
        raise RuntimeError(
            "gradio_client is required for remote ZeroGPU separation. "
            "Install with `pip install gradio-client`."
        ) from exc

    model_lbl = _localized_model_label(spec, locale)
    hf_token = os.getenv("HF_TOKEN", "").strip() or None

    with tempfile.TemporaryDirectory(prefix="vocal_sep_remote_") as tmp:
        in_wav = Path(tmp) / "input_mix.wav"
        sf.write(in_wav, np.clip(audio, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")

        if progress_cb is not None:
            progress_cb(0.15, t("progress.loadSepModel", locale, model=model_lbl))

        client = Client(space_id, token=hf_token)

        if progress_cb is not None:
            progress_cb(0.45, t("progress.separating", locale, model=model_lbl))

        result = client.predict(
            audio_path=handle_file(str(in_wav)),
            model_id=spec.id,
            api_name="/separate_vocals",
        )
        out_path = Path(result[0] if isinstance(result, (list, tuple)) else result)
        if not out_path.exists():
            raise RuntimeError(t("separation.errNoOutput", locale))

        vocal_data, out_sr = sf.read(out_path, dtype="float32", always_2d=True)
        if progress_cb is not None:
            progress_cb(0.95, t("progress.alignSr", locale))
        return _align_separated_audio(audio, sr, vocal_data, int(out_sr))


def _run_audio_separator_backend(
    audio: np.ndarray,
    sr: int,
    spec: SeparationModelSpec,
    use_autocast: bool,
    progress_cb: Callable[[float, str], None] | None = None,
    locale: str = DEFAULT_LOCALE,
) -> np.ndarray:
    """Execute audio-separator on an in-memory float32 array via a temporary WAV."""
    model_dir = get_model_cache_dir()
    already_cached = _is_model_cached(model_dir, spec.filename)
    model_lbl = _localized_model_label(spec, locale)

    with _SEP_LOCK, tempfile.TemporaryDirectory(prefix="vocal_sep_") as tmp:
        tmp_dir = Path(tmp)
        in_wav = tmp_dir / "input_mix.wav"
        out_dir = tmp_dir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Write float32 WAV cleanly (preserving stereo if present for optimal separation)
        sf.write(in_wav, np.clip(audio, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_24")

        if progress_cb is not None:
            if already_cached:
                progress_cb(0.15, t("progress.loadSepModel", locale, model=model_lbl))
            else:
                progress_cb(0.10, t("progress.downloadSepModel", locale, filename=spec.filename))

        sep = _get_or_load_separator(
            spec.filename,
            output_dir=out_dir,
            use_autocast=use_autocast,
            vocal_stem=spec.vocal_stem,
        )

        if progress_cb is not None:
            progress_cb(0.45, t("progress.separating", locale, model=model_lbl))

        output_files = sep.separate(str(in_wav))
        vocal_path = _pick_vocal_output_file(list(output_files), out_dir)
        vocal_data, out_sr = sf.read(vocal_path, dtype="float32", always_2d=True)

        if progress_cb is not None:
            progress_cb(0.95, t("progress.alignSr", locale))

        return _align_separated_audio(audio, sr, vocal_data, int(out_sr))


def separate_vocals(
    audio: np.ndarray,
    sr: int,
    config: SeparationConfig | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    backend_fn: Callable[
        [np.ndarray, int, SeparationModelSpec, bool, Callable[[float, str], None] | None],
        np.ndarray,
    ]
    | None = None,
    locale: str = DEFAULT_LOCALE,
) -> SeparationOutput:
    """Separate clean vocals from ``audio`` (mono ``(N,)`` or stereo ``(N, C)``).

    When ``config.enabled`` is False, returns a copy of the input audio immediately
    with zero model loading overhead.
    """
    canonical = normalize_locale(locale)
    cfg = config or SeparationConfig(enabled=False)
    spec = resolve_model_spec(cfg.model)
    model_lbl = _localized_model_label(spec, canonical)
    channels = int(audio.shape[1]) if audio.ndim == 2 else 1

    if not cfg.enabled or audio.size == 0:
        return SeparationOutput(
            audio=audio.astype(np.float32, copy=True),
            sample_rate=sr,
            stats=SeparationStats(
                enabled=False,
                model_id=spec.id,
                model_filename=spec.filename,
                model_label=model_lbl,
                device="bypass",
                elapsed_s=0.0,
                vocal_rms_db=_rms_db(audio),
                removed_energy_pct=0.0,
                input_channels=channels,
                sample_rate=sr,
            ),
        )

    t0 = time.perf_counter()
    dev_info = detect_compute_device(canonical)
    use_autocast = bool(cfg.use_autocast and dev_info["cuda_available"])

    logger.info(
        "[separation] starting model=%s (%s) device=%s sr=%d ch=%d dur=%.2fs",
        spec.id,
        spec.filename,
        dev_info["device"],
        sr,
        channels,
        audio.shape[0] / float(sr),
    )

    if backend_fn is not None:
        vocal_audio = backend_fn(audio, sr, spec, use_autocast, progress_cb)
    elif get_remote_separation_space():
        vocal_audio = _run_remote_gradio_backend(
            audio, sr, spec, progress_cb, locale=canonical
        )
    else:
        vocal_audio = _run_audio_separator_backend(
            audio, sr, spec, use_autocast, progress_cb, locale=canonical
        )
    elapsed = round(time.perf_counter() - t0, 2)

    # Estimate fraction of original mix energy removed (accompaniment / reverb / bleed)
    orig_energy = float(np.mean(audio.astype(np.float64) ** 2)) + 1e-12
    voc_energy = float(np.mean(vocal_audio.astype(np.float64) ** 2))
    removed_pct = round(float(np.clip((1.0 - voc_energy / orig_energy) * 100.0, 0.0, 99.9)), 1)

    logger.info(
        "[separation] done model=%s elapsed=%.2fs removed_energy=%.1f%%",
        spec.id,
        elapsed,
        removed_pct,
    )

    return SeparationOutput(
        audio=vocal_audio.astype(np.float32, copy=False),
        sample_rate=sr,
        stats=SeparationStats(
            enabled=True,
            model_id=spec.id,
            model_filename=spec.filename,
            model_label=model_lbl,
            device=str(dev_info["device"]),
            elapsed_s=elapsed,
            vocal_rms_db=_rms_db(vocal_audio),
            removed_energy_pct=removed_pct,
            input_channels=channels,
            sample_rate=sr,
        ),
    )
