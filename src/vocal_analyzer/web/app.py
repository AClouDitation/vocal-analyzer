"""FastAPI server for the interactive Vocal Analyzer debug workbench."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from vocal_analyzer import __version__
from vocal_analyzer.audio import (
    TARGET_SR,
    audio_to_wav_bytes,
    generate_demo_vocal,
    load_audio_native,
    to_mono_resampled,
)
from vocal_analyzer.classifier import (
    EDGE_SCALE_LEVELS,
    LARYNX_SCALE_LEVELS,
    TENSION_SCALE_LEVELS,
    TWANG_SCALE_LEVELS,
    VOICE_PRESETS,
    ClassifierParams,
)
from vocal_analyzer.denoise import DenoiseConfig, preprocess_audio
from vocal_analyzer.diagnosis import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_MODEL_OPTIONS,
    build_diagnosis_context,
    build_user_prompt,
    generate_vocal_diagnosis,
    get_vocal_coach_system_prompt,
    resolve_gemini_api_key,
)
from vocal_analyzer.i18n import (
    DEFAULT_LOCALE,
    get_locale_bundle,
    normalize_locale,
    t,
)
from vocal_analyzer.pipeline import AnalysisResult, analyze_samples, reclassify_analysis
from vocal_analyzer.registers import REGISTER_INFO, VocalRegister
from vocal_analyzer.separation import (
    DEFAULT_SEPARATION_MODEL,
    SeparationConfig,
    SeparationStats,
    get_separation_runtime_info,
    separate_vocals,
)

STATIC_DIR = Path(__file__).parent / "static"
MAX_CACHED_SESSIONS = 8


class ClassifierParamsSchema(BaseModel):
    passaggio_1_midi: float = Field(default=64.0, ge=40.0, le=84.0)
    passaggio_2_midi: float = Field(default=69.0, ge=44.0, le=90.0)
    larynx_neutral_f3_hz: float = Field(default=2600.0, ge=2000.0, le=3500.0)
    h1_h2_chest_db: float = Field(default=1.0, ge=-12.0, le=12.0)
    h1_h2_falsetto_db: float = Field(default=16.0, ge=6.0, le=30.0)
    hnr_breathy_db: float = Field(default=9.0, ge=-2.0, le=20.0)
    hnr_clean_db: float = Field(default=21.0, ge=10.0, le=34.0)
    cpp_breathy_db: float = Field(default=8.0, ge=0.0, le=18.0)
    cpp_clean_db: float = Field(default=18.0, ge=8.0, le=32.0)
    weight_bias: float = Field(default=0.0, ge=-0.4, le=0.4)
    breathiness_bias: float = Field(default=0.0, ge=-0.4, le=0.4)
    smoothing_ms: float = Field(default=140.0, ge=20.0, le=600.0)
    min_segment_ms: float = Field(default=160.0, ge=40.0, le=800.0)

    def to_dataclass(self) -> ClassifierParams:
        return ClassifierParams(
            passaggio_1_midi=self.passaggio_1_midi,
            passaggio_2_midi=self.passaggio_2_midi,
            larynx_neutral_f3_hz=self.larynx_neutral_f3_hz,
            h1_h2_chest_db=self.h1_h2_chest_db,
            h1_h2_falsetto_db=self.h1_h2_falsetto_db,
            hnr_breathy_db=self.hnr_breathy_db,
            hnr_clean_db=self.hnr_clean_db,
            cpp_breathy_db=self.cpp_breathy_db,
            cpp_clean_db=self.cpp_clean_db,
            weight_bias=self.weight_bias,
            breathiness_bias=self.breathiness_bias,
            smoothing_ms=self.smoothing_ms,
            min_segment_ms=self.min_segment_ms,
        )


class DenoiseConfigSchema(BaseModel):
    enabled: bool = True
    highpass_hz: float = Field(default=75.0, ge=0.0, le=250.0)
    denoise_strength: float = Field(default=0.45, ge=0.0, le=1.0)
    spectral_floor_db: float = Field(default=-22.0, ge=-48.0, le=-3.0)
    gate_enabled: bool = True
    gate_threshold_db: float = Field(default=-40.0, ge=-72.0, le=-6.0)
    gate_hysteresis_db: float = Field(default=4.0, ge=0.0, le=16.0)
    gate_attack_ms: float = Field(default=8.0, ge=0.5, le=150.0)
    gate_hold_ms: float = Field(default=60.0, ge=0.0, le=400.0)
    gate_release_ms: float = Field(default=120.0, ge=5.0, le=800.0)
    gate_range_db: float = Field(default=-45.0, ge=-80.0, le=0.0)

    def to_dataclass(self) -> DenoiseConfig:
        return DenoiseConfig(
            enabled=self.enabled,
            highpass_hz=self.highpass_hz,
            denoise_strength=self.denoise_strength,
            spectral_floor_db=self.spectral_floor_db,
            gate_enabled=self.gate_enabled,
            gate_threshold_db=self.gate_threshold_db,
            gate_hysteresis_db=self.gate_hysteresis_db,
            gate_attack_ms=self.gate_attack_ms,
            gate_hold_ms=self.gate_hold_ms,
            gate_release_ms=self.gate_release_ms,
            gate_range_db=self.gate_range_db,
        )


class SeparationConfigSchema(BaseModel):
    enabled: bool = True
    model: str = Field(default=DEFAULT_SEPARATION_MODEL, min_length=2, max_length=200)
    use_autocast: bool = True

    def to_dataclass(self) -> SeparationConfig:
        return SeparationConfig(
            enabled=self.enabled,
            model=self.model,
            use_autocast=self.use_autocast,
        )


class ReprocessRequestSchema(BaseModel):
    separation: SeparationConfigSchema | None = None
    denoise: DenoiseConfigSchema = Field(default_factory=DenoiseConfigSchema)
    params: ClassifierParamsSchema = Field(default_factory=ClassifierParamsSchema)
    auto_calibrate: bool = True
    locale: str = Field(default=DEFAULT_LOCALE, max_length=32)


class DiagnosisRequestSchema(BaseModel):
    model: str = Field(default=DEFAULT_GEMINI_MODEL, min_length=2, max_length=120)
    api_key: str | None = Field(default=None)
    user_notes: str = Field(default="", max_length=1000)
    locale: str = Field(default=DEFAULT_LOCALE, max_length=32)


@dataclass
class _SessionEntry:
    filename: str
    raw_native_audio: np.ndarray
    raw_native_sr: int
    raw_audio: np.ndarray
    sample_rate: int
    raw_wav_bytes: bytes
    vocal_wav_bytes: bytes
    wav_bytes: bytes
    separated_cache: dict[str, tuple[np.ndarray, SeparationStats, bytes]]
    result: AnalysisResult


@dataclass
class _JobState:
    job_id: str
    status: str = "running"  # "running" | "done" | "error"
    progress: float = 0.0
    stage: str = "Preparing..."
    error: str | None = None
    result: dict[str, object] | None = None


MAX_CACHED_JOBS = 16


def _env_debug_enabled() -> bool:
    return os.getenv("VOCAL_ANALYZER_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}


def _resolve_cors_origins() -> list[str]:
    raw = os.getenv("VOCAL_ANALYZER_CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "https://aclouditation.github.io",
        "http://localhost:8765",
        "http://127.0.0.1:8765",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def _resolve_max_upload_bytes() -> int:
    raw = os.getenv("VOCAL_ANALYZER_MAX_UPLOAD_MB", "").strip()
    if raw:
        try:
            mb = max(1.0, float(raw))
            return int(mb * 1024 * 1024)
        except ValueError:
            pass
    return 35 * 1024 * 1024  # 35 MB default upload guard


def create_app(debug: bool | None = None) -> FastAPI:
    debug_enabled = _env_debug_enabled() if debug is None else debug
    max_upload_bytes = _resolve_max_upload_bytes()
    app = FastAPI(title="Vocal Analyzer Debug Workbench", version=__version__)
    cors_origins = _resolve_cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    sessions: OrderedDict[str, _SessionEntry] = OrderedDict()
    jobs: OrderedDict[str, _JobState] = OrderedDict()
    lock = threading.Lock()

    def _store_session(
        filename: str,
        raw_native_audio: np.ndarray,
        raw_native_sr: int,
        raw_audio: np.ndarray,
        sample_rate: int,
        raw_wav_bytes: bytes,
        vocal_wav_bytes: bytes,
        processed_wav_bytes: bytes,
        separated_cache: dict[str, tuple[np.ndarray, SeparationStats, bytes]],
        result: AnalysisResult,
        session_id: str | None = None,
    ) -> str:
        sid = session_id or uuid.uuid4().hex[:12]
        with lock:
            sessions[sid] = _SessionEntry(
                filename=filename,
                raw_native_audio=raw_native_audio,
                raw_native_sr=raw_native_sr,
                raw_audio=raw_audio,
                sample_rate=sample_rate,
                raw_wav_bytes=raw_wav_bytes,
                vocal_wav_bytes=vocal_wav_bytes,
                wav_bytes=processed_wav_bytes,
                separated_cache=separated_cache,
                result=result,
            )
            while len(sessions) > MAX_CACHED_SESSIONS:
                sessions.popitem(last=False)
        return sid

    def _create_job(stage: str = "Preparing...") -> _JobState:
        job_id = uuid.uuid4().hex[:12]
        job = _JobState(job_id=job_id, status="running", progress=1.0, stage=stage)
        with lock:
            jobs[job_id] = job
            while len(jobs) > MAX_CACHED_JOBS:
                jobs.popitem(last=False)
        return job

    def _update_job(job: _JobState, progress_pct: float, stage: str) -> None:
        with lock:
            job.progress = round(max(0.0, min(100.0, progress_pct)), 1)
            job.stage = stage

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/health")
    async def health_check() -> dict[str, object]:
        sep_info = get_separation_runtime_info()
        return {
            "status": "ok",
            "version": __version__,
            "separation_available": sep_info["available"],
            "separation_device": sep_info["device"],
            "remote_separation_space": sep_info["remote_space"],
            "max_upload_mb": round(max_upload_bytes / (1024 * 1024), 1),
        }

    @app.get("/api/i18n")
    async def get_i18n_default(request: Request, lang: str | None = None) -> dict[str, object]:
        resolved = normalize_locale(lang or request.headers.get("accept-language"))
        return get_locale_bundle(resolved)

    @app.get("/api/i18n/{locale}")
    async def get_i18n_locale(locale: str) -> dict[str, object]:
        return get_locale_bundle(locale)

    @app.get("/api/meta")
    async def get_meta(request: Request, lang: str | None = None) -> dict[str, object]:
        resolved_locale = normalize_locale(lang or request.headers.get("accept-language"))
        sep_runtime = get_separation_runtime_info(resolved_locale)
        return {
            "version": __version__,
            "debug": debug_enabled,
            "i18n": get_locale_bundle(resolved_locale),
            "registers": [REGISTER_INFO[r].to_dict() for r in VocalRegister],
            "edge_scale": list(EDGE_SCALE_LEVELS),
            "larynx_scale": list(LARYNX_SCALE_LEVELS),
            "twang_scale": list(TWANG_SCALE_LEVELS),
            "tension_scale": list(TENSION_SCALE_LEVELS),
            "presets": VOICE_PRESETS,
            "default_params": ClassifierParams().to_dict(),
            "default_separation": SeparationConfig(
                enabled=bool(sep_runtime["available"]),
                model=DEFAULT_SEPARATION_MODEL,
            ).to_dict(),
            "separation": sep_runtime,
            "default_denoise": DenoiseConfig().to_dict(),
            "gemini": {
                "default_model": DEFAULT_GEMINI_MODEL,
                "models": list(GEMINI_MODEL_OPTIONS),
                "has_server_api_key": bool(resolve_gemini_api_key()),
            },
        }

    def _session_response(
        session_id: str,
        filename: str,
        result: AnalysisResult,
    ) -> dict[str, object]:
        rev = uuid.uuid4().hex[:6]
        return {
            "session_id": session_id,
            "filename": filename,
            "audio_url": f"/api/sessions/{session_id}/audio?mode=processed&rev={rev}",
            "vocals_audio_url": f"/api/sessions/{session_id}/audio?mode=vocals&rev={rev}",
            "raw_audio_url": f"/api/sessions/{session_id}/audio?mode=raw&rev={rev}",
            "analysis": result.to_dict(),
        }

    def _run_pipeline_and_store(
        filename: str,
        raw_native_audio: np.ndarray,
        raw_native_sr: int,
        raw_audio: np.ndarray,
        sr: int,
        cls_params: ClassifierParams,
        dn_cfg: DenoiseConfig,
        sep_cfg: SeparationConfig,
        auto_calibrate: bool,
        progress_cb=None,
        existing_session_id: str | None = None,
        existing_raw_wav: bytes | None = None,
        existing_sep_cache: dict[str, tuple[np.ndarray, SeparationStats, bytes]] | None = None,
        locale: str = DEFAULT_LOCALE,
    ) -> dict[str, object]:
        raw_wav = existing_raw_wav or audio_to_wav_bytes(raw_audio, sr=sr)
        sep_cache: dict[str, tuple[np.ndarray, SeparationStats, bytes]] = (
            dict(existing_sep_cache) if existing_sep_cache is not None else {}
        )

        # Stage 0: AI Vocal Separation (with per-model stem cache so tweaking
        # denoise/gate sliders never re-runs GPU separation unnecessarily)
        if sep_cfg.enabled:
            cache_key = sep_cfg.model
            if cache_key in sep_cache:
                vocal_mono, sep_stats, vocal_wav = sep_cache[cache_key]
                if progress_cb is not None:
                    lbl_key = f"separation.models.{sep_stats.model_id}.label"
                    lbl = t(lbl_key, locale)
                    progress_cb(
                        0.12,
                        t(
                            "progress.reuseSep",
                            locale,
                            model=lbl if lbl != lbl_key else sep_stats.model_label,
                        ),
                    )
                after_sep = 0.14
            else:
                sep_out = separate_vocals(
                    raw_native_audio,
                    sr=raw_native_sr,
                    config=sep_cfg,
                    progress_cb=(
                        (lambda frac, st: progress_cb(0.02 + 0.44 * frac, st))
                        if progress_cb is not None
                        else None
                    ),
                    locale=locale,
                )
                vocal_mono, _ = to_mono_resampled(sep_out.audio, sr=raw_native_sr, target_sr=sr)
                vocal_wav = audio_to_wav_bytes(vocal_mono, sr=sr)
                sep_stats = sep_out.stats
                sep_cache[cache_key] = (vocal_mono, sep_stats, vocal_wav)
                after_sep = 0.48
        else:
            sep_stats = separate_vocals(
                raw_native_audio, sr=raw_native_sr, config=sep_cfg, locale=locale
            ).stats
            vocal_mono = raw_audio
            vocal_wav = raw_wav
            after_sep = 0.04

        rem = 0.94 - after_sep
        if progress_cb is not None:
            progress_cb(
                after_sep + 0.04 * rem,
                t("progress.denoiseGate", locale),
            )
        dn_out = preprocess_audio(vocal_mono, sr=sr, config=dn_cfg)
        result = analyze_samples(
            dn_out.audio,
            sr=sr,
            params=cls_params,
            progress_cb=(
                (lambda frac, st: progress_cb(after_sep + (0.10 + 0.88 * frac) * rem, st))
                if progress_cb is not None
                else None
            ),
            auto_calibrate=auto_calibrate,
            denoise_config=DenoiseConfig(enabled=False),
            separation_config=SeparationConfig(enabled=False),
            locale=locale,
        )
        result.separation_config = sep_cfg
        result.separation_stats = sep_stats
        result.denoise_config = dn_cfg
        result.denoise_stats = dn_out.stats
        result.gate_envelope = dn_out.gate_envelope

        if progress_cb is not None:
            progress_cb(0.95, t("progress.encodeAudio", locale))
        proc_wav = audio_to_wav_bytes(dn_out.audio, sr=sr) if dn_cfg.enabled else vocal_wav
        sid = _store_session(
            filename=filename,
            raw_native_audio=raw_native_audio,
            raw_native_sr=raw_native_sr,
            raw_audio=raw_audio,
            sample_rate=sr,
            raw_wav_bytes=raw_wav,
            vocal_wav_bytes=vocal_wav,
            processed_wav_bytes=proc_wav,
            separated_cache=sep_cache,
            result=result,
            session_id=existing_session_id,
        )
        return _session_response(sid, filename, result)

    def _parse_separation_form(
        separation_json: str | None,
        separate: bool | None,
    ) -> SeparationConfig:
        if separation_json:
            try:
                return SeparationConfigSchema.model_validate(
                    json.loads(separation_json)
                ).to_dataclass()
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid separation JSON: {exc}"
                ) from exc
        if separate is not None:
            return SeparationConfig(enabled=bool(separate))
        return SeparationConfig(enabled=False)

    @app.post("/api/demo")
    async def run_demo(
        params: ClassifierParamsSchema | None = None,
        auto_calibrate: bool = True,
    ) -> dict[str, object]:
        audio, sr = generate_demo_vocal(sr=TARGET_SR)
        cls_params = params.to_dataclass() if params is not None else ClassifierParams()
        return _run_pipeline_and_store(
            filename="demo_6_registers.wav",
            raw_native_audio=audio[:, None],
            raw_native_sr=sr,
            raw_audio=audio,
            sr=sr,
            cls_params=cls_params,
            dn_cfg=DenoiseConfig(enabled=False),
            sep_cfg=SeparationConfig(enabled=False),
            auto_calibrate=auto_calibrate,
        )

    @app.post("/api/analyze")
    async def analyze_upload(
        file: Annotated[UploadFile, File()],
        params_json: Annotated[str | None, Form()] = None,
        denoise_json: Annotated[str | None, Form()] = None,
        separation_json: Annotated[str | None, Form()] = None,
        separate: Annotated[bool | None, Form()] = None,
        auto_calibrate: Annotated[bool, Form()] = True,
    ) -> dict[str, object]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw) > max_upload_bytes:
            limit_mb = round(max_upload_bytes / (1024 * 1024), 1)
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {limit_mb} MB.",
            )

        cls_params = ClassifierParams()
        if params_json:
            try:
                parsed = ClassifierParamsSchema.model_validate(json.loads(params_json))
                cls_params = parsed.to_dataclass()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid params JSON: {exc}") from exc

        dn_cfg = DenoiseConfig()
        if denoise_json:
            try:
                dn_cfg = DenoiseConfigSchema.model_validate(json.loads(denoise_json)).to_dataclass()
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid denoise JSON: {exc}"
                ) from exc

        sep_cfg = _parse_separation_form(separation_json, separate)

        try:
            native_audio, native_sr = load_audio_native(raw)
            audio, sr = to_mono_resampled(native_audio, sr=native_sr, target_sr=TARGET_SR)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Could not decode audio file ({file.filename}). "
                    f"Supported formats: WAV, FLAC, OGG, MP3. Error: {exc}"
                ),
            ) from exc

        filename = file.filename or "recording.wav"
        return _run_pipeline_and_store(
            filename=filename,
            raw_native_audio=native_audio,
            raw_native_sr=native_sr,
            raw_audio=audio,
            sr=sr,
            cls_params=cls_params,
            dn_cfg=dn_cfg,
            sep_cfg=sep_cfg,
            auto_calibrate=auto_calibrate,
        )

    @app.post("/api/jobs/demo")
    async def start_demo_job(
        params: ClassifierParamsSchema | None = None,
        auto_calibrate: bool = True,
        lang: str = DEFAULT_LOCALE,
    ) -> dict[str, object]:
        cls_params = params.to_dataclass() if params is not None else ClassifierParams()
        job_locale = normalize_locale(lang)
        job = _create_job(t("progress.startDemo", job_locale))

        def _worker() -> None:
            try:
                _update_job(job, 6.0, t("progress.synthDemo", job_locale))
                audio, sr = generate_demo_vocal(sr=TARGET_SR)
                payload = _run_pipeline_and_store(
                    filename="demo_6_registers.wav",
                    raw_native_audio=audio[:, None],
                    raw_native_sr=sr,
                    raw_audio=audio,
                    sr=sr,
                    cls_params=cls_params,
                    dn_cfg=DenoiseConfig(enabled=False),
                    sep_cfg=SeparationConfig(enabled=False),
                    auto_calibrate=auto_calibrate,
                    progress_cb=lambda frac, st: _update_job(job, 8.0 + 90.0 * frac, st),
                    locale=job_locale,
                )
                with lock:
                    job.progress = 100.0
                    job.stage = t("progress.done", job_locale)
                    job.status = "done"
                    job.result = payload
            except Exception as exc:
                with lock:
                    job.status = "error"
                    job.error = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job.job_id}

    @app.post("/api/jobs/analyze")
    async def start_analyze_job(
        file: Annotated[UploadFile, File()],
        params_json: Annotated[str | None, Form()] = None,
        denoise_json: Annotated[str | None, Form()] = None,
        separation_json: Annotated[str | None, Form()] = None,
        separate: Annotated[bool | None, Form()] = None,
        auto_calibrate: Annotated[bool, Form()] = True,
        locale: Annotated[str, Form()] = DEFAULT_LOCALE,
    ) -> dict[str, object]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw) > max_upload_bytes:
            limit_mb = round(max_upload_bytes / (1024 * 1024), 1)
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {limit_mb} MB.",
            )

        cls_params = ClassifierParams()
        if params_json:
            try:
                parsed = ClassifierParamsSchema.model_validate(json.loads(params_json))
                cls_params = parsed.to_dataclass()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid params JSON: {exc}") from exc

        dn_cfg = DenoiseConfig()
        if denoise_json:
            try:
                dn_cfg = DenoiseConfigSchema.model_validate(json.loads(denoise_json)).to_dataclass()
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid denoise JSON: {exc}"
                ) from exc

        sep_cfg = _parse_separation_form(separation_json, separate)
        job_locale = normalize_locale(locale)

        filename = file.filename or "recording.wav"
        job = _create_job(t("progress.preparing", job_locale))

        def _worker() -> None:
            try:
                _update_job(
                    job,
                    4.0,
                    t(
                        "progress.decodeNative" if sep_cfg.enabled else "progress.decodeResample",
                        job_locale,
                    ),
                )
                try:
                    native_audio, native_sr = load_audio_native(raw)
                    audio, sr = to_mono_resampled(native_audio, sr=native_sr, target_sr=TARGET_SR)
                except Exception as exc:
                    raise ValueError(
                        f"Could not decode audio file ({filename}). "
                        f"Supported formats: WAV, FLAC, OGG, MP3. Error: {exc}"
                    ) from exc

                payload = _run_pipeline_and_store(
                    filename=filename,
                    raw_native_audio=native_audio,
                    raw_native_sr=native_sr,
                    raw_audio=audio,
                    sr=sr,
                    cls_params=cls_params,
                    dn_cfg=dn_cfg,
                    sep_cfg=sep_cfg,
                    auto_calibrate=auto_calibrate,
                    progress_cb=lambda frac, st: _update_job(job, 8.0 + 90.0 * frac, st),
                    locale=job_locale,
                )
                with lock:
                    job.progress = 100.0
                    job.stage = t("progress.done", job_locale)
                    job.status = "done"
                    job.result = payload
            except Exception as exc:
                with lock:
                    job.status = "error"
                    job.error = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job.job_id}

    @app.post("/api/sessions/{session_id}/reprocess")
    async def reprocess_session_job(
        session_id: str,
        req: ReprocessRequestSchema,
    ) -> dict[str, object]:
        entry = sessions.get(session_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Session not found or expired.")

        job_locale = normalize_locale(req.locale)
        job = _create_job(t("progress.denoiseGate", job_locale))
        dn_cfg = req.denoise.to_dataclass()
        if req.separation is not None:
            sep_cfg = req.separation.to_dataclass()
        elif entry.result.separation_config is not None:
            sep_cfg = entry.result.separation_config
        else:
            sep_cfg = SeparationConfig(enabled=False)
        cls_params = req.params.to_dataclass()
        raw_native_audio = entry.raw_native_audio
        raw_native_sr = entry.raw_native_sr
        raw_audio = entry.raw_audio
        sr = entry.sample_rate
        filename = entry.filename
        raw_wav = entry.raw_wav_bytes
        sep_cache = entry.separated_cache

        def _worker() -> None:
            try:
                payload = _run_pipeline_and_store(
                    filename=filename,
                    raw_native_audio=raw_native_audio,
                    raw_native_sr=raw_native_sr,
                    raw_audio=raw_audio,
                    sr=sr,
                    cls_params=cls_params,
                    dn_cfg=dn_cfg,
                    sep_cfg=sep_cfg,
                    auto_calibrate=req.auto_calibrate,
                    progress_cb=lambda frac, st: _update_job(job, 5.0 + 93.0 * frac, st),
                    existing_session_id=session_id,
                    existing_raw_wav=raw_wav,
                    existing_sep_cache=sep_cache,
                    locale=job_locale,
                )
                with lock:
                    job.progress = 100.0
                    job.stage = t("progress.done", job_locale)
                    job.status = "done"
                    job.result = payload
            except Exception as exc:
                with lock:
                    job.status = "error"
                    job.error = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job.job_id}

    @app.get("/api/jobs/{job_id}")
    async def get_job_status(job_id: str) -> dict[str, object]:
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found or expired.")
            payload: dict[str, object] = {
                "job_id": job.job_id,
                "status": job.status,
                "progress": job.progress,
                "stage": job.stage,
                "error": job.error,
            }
            if job.status == "done":
                payload["result"] = job.result
            return payload

    @app.post("/api/sessions/{session_id}/reclassify")
    async def reclassify_session(
        session_id: str,
        params: ClassifierParamsSchema,
    ) -> dict[str, object]:
        entry = sessions.get(session_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Session not found or expired.")
        updated = reclassify_analysis(entry.result, params.to_dataclass())
        entry.result = updated
        return {
            "session_id": session_id,
            "filename": entry.filename,
            "audio_url": f"/api/sessions/{session_id}/audio",
            "analysis": updated.to_dict(),
        }

    @app.get("/api/sessions/{session_id}/diagnosis-context")
    async def get_session_diagnosis_context(
        session_id: str,
        user_notes: str = "",
        model: str = DEFAULT_GEMINI_MODEL,
        locale: str = DEFAULT_LOCALE,
    ) -> dict[str, object]:
        entry = sessions.get(session_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Session not found or expired.")
        resolved_locale = normalize_locale(locale)
        ctx = build_diagnosis_context(
            entry.result,
            filename=entry.filename,
            user_notes=user_notes,
            locale=resolved_locale,
        )
        payload: dict[str, object] = {"session_id": session_id, "context": ctx}
        if debug_enabled:
            payload["debug_prompt"] = {
                "model": model,
                "locale": resolved_locale,
                "temperature": 0.4,
                "store": False,
                "system_instruction": get_vocal_coach_system_prompt(resolved_locale),
                "input": build_user_prompt(ctx, locale=resolved_locale),
            }
        return payload

    @app.post("/api/sessions/{session_id}/diagnose")
    async def diagnose_session(
        session_id: str,
        req: DiagnosisRequestSchema,
    ) -> dict[str, object]:
        entry = sessions.get(session_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Session not found or expired.")
        resolved_locale = normalize_locale(req.locale)
        try:
            report = await asyncio.to_thread(
                generate_vocal_diagnosis,
                result=entry.result,
                filename=entry.filename,
                model=req.model,
                api_key=req.api_key,
                user_notes=req.user_notes,
                locale=resolved_locale,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Gemini API call failed (model={req.model}): {exc}",
            ) from exc
        return report.to_dict(include_debug_prompt=debug_enabled)

    @app.get("/api/sessions/{session_id}/audio")
    async def get_session_audio(session_id: str, mode: str = "processed") -> Response:
        entry = sessions.get(session_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Session not found or expired.")
        if mode == "raw":
            audio_bytes = entry.raw_wav_bytes
        elif mode == "vocals":
            audio_bytes = entry.vocal_wav_bytes
        else:
            audio_bytes = entry.wav_bytes
        return Response(content=audio_bytes, media_type="audio/wav")

    return app


app = create_app()
