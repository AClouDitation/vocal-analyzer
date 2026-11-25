"""FastAPI server for the interactive Vocal Analyzer debug workbench."""

from __future__ import annotations

import json
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from vocal_analyzer import __version__
from vocal_analyzer.audio import TARGET_SR, audio_to_wav_bytes, generate_demo_vocal, load_audio
from vocal_analyzer.classifier import (
    EDGE_SCALE_LEVELS,
    LARYNX_SCALE_LEVELS,
    TENSION_SCALE_LEVELS,
    TWANG_SCALE_LEVELS,
    VOICE_PRESETS,
    ClassifierParams,
)
from vocal_analyzer.pipeline import AnalysisResult, analyze_samples, reclassify_analysis
from vocal_analyzer.registers import REGISTER_INFO, VocalRegister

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


@dataclass
class _SessionEntry:
    filename: str
    wav_bytes: bytes
    result: AnalysisResult


@dataclass
class _JobState:
    job_id: str
    status: str = "running"  # "running" | "done" | "error"
    progress: float = 0.0
    stage: str = "准备中..."
    error: str | None = None
    result: dict[str, object] | None = None


MAX_CACHED_JOBS = 16


def create_app() -> FastAPI:
    app = FastAPI(title="Vocal Analyzer Debug Workbench", version=__version__)
    sessions: OrderedDict[str, _SessionEntry] = OrderedDict()
    jobs: OrderedDict[str, _JobState] = OrderedDict()
    lock = threading.Lock()

    def _store_session(filename: str, wav_bytes: bytes, result: AnalysisResult) -> str:
        session_id = uuid.uuid4().hex[:12]
        with lock:
            sessions[session_id] = _SessionEntry(
                filename=filename,
                wav_bytes=wav_bytes,
                result=result,
            )
            while len(sessions) > MAX_CACHED_SESSIONS:
                sessions.popitem(last=False)
        return session_id

    def _create_job(stage: str = "等待处理...") -> _JobState:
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
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/meta")
    async def get_meta() -> dict[str, object]:
        return {
            "version": __version__,
            "registers": [REGISTER_INFO[r].to_dict() for r in VocalRegister],
            "edge_scale": list(EDGE_SCALE_LEVELS),
            "larynx_scale": list(LARYNX_SCALE_LEVELS),
            "twang_scale": list(TWANG_SCALE_LEVELS),
            "tension_scale": list(TENSION_SCALE_LEVELS),
            "presets": VOICE_PRESETS,
            "default_params": ClassifierParams().to_dict(),
        }

    @app.post("/api/demo")
    async def run_demo(params: ClassifierParamsSchema | None = None) -> dict[str, object]:
        audio, sr = generate_demo_vocal(sr=TARGET_SR)
        cls_params = params.to_dataclass() if params is not None else ClassifierParams()
        result = analyze_samples(audio, sr=sr, params=cls_params)
        wav_bytes = audio_to_wav_bytes(audio, sr=sr)
        session_id = _store_session("demo_6_registers.wav", wav_bytes, result)
        return {
            "session_id": session_id,
            "filename": "demo_6_registers.wav",
            "audio_url": f"/api/sessions/{session_id}/audio",
            "analysis": result.to_dict(),
        }

    @app.post("/api/analyze")
    async def analyze_upload(
        file: Annotated[UploadFile, File()],
        params_json: Annotated[str | None, Form()] = None,
    ) -> dict[str, object]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        cls_params = ClassifierParams()
        if params_json:
            try:
                parsed = ClassifierParamsSchema.model_validate(json.loads(params_json))
                cls_params = parsed.to_dataclass()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid params JSON: {exc}") from exc

        try:
            audio, sr = load_audio(raw, target_sr=TARGET_SR)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Could not decode audio file ({file.filename}). "
                    f"Supported formats: WAV, FLAC, OGG, MP3. Error: {exc}"
                ),
            ) from exc

        result = analyze_samples(audio, sr=sr, params=cls_params)
        wav_bytes = audio_to_wav_bytes(audio, sr=sr)
        filename = file.filename or "recording.wav"
        session_id = _store_session(filename, wav_bytes, result)
        return {
            "session_id": session_id,
            "filename": filename,
            "audio_url": f"/api/sessions/{session_id}/audio",
            "analysis": result.to_dict(),
        }

    @app.post("/api/jobs/demo")
    async def start_demo_job(params: ClassifierParamsSchema | None = None) -> dict[str, object]:
        cls_params = params.to_dataclass() if params is not None else ClassifierParams()
        job = _create_job("生成 6 声区测试音...")

        def _worker() -> None:
            try:
                _update_job(job, 6.0, "合成 6 声区测试音频...")
                audio, sr = generate_demo_vocal(sr=TARGET_SR)
                result = analyze_samples(
                    audio,
                    sr=sr,
                    params=cls_params,
                    progress_cb=lambda frac, st: _update_job(job, 10.0 + 84.0 * frac, st),
                )
                _update_job(job, 96.0, "编码播放音频 (WAV)...")
                wav_bytes = audio_to_wav_bytes(audio, sr=sr)
                session_id = _store_session("demo_6_registers.wav", wav_bytes, result)
                with lock:
                    job.progress = 100.0
                    job.stage = "完成"
                    job.status = "done"
                    job.result = {
                        "session_id": session_id,
                        "filename": "demo_6_registers.wav",
                        "audio_url": f"/api/sessions/{session_id}/audio",
                        "analysis": result.to_dict(),
                    }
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
    ) -> dict[str, object]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        cls_params = ClassifierParams()
        if params_json:
            try:
                parsed = ClassifierParamsSchema.model_validate(json.loads(params_json))
                cls_params = parsed.to_dataclass()
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid params JSON: {exc}") from exc

        filename = file.filename or "recording.wav"
        job = _create_job("解码并重采样音频...")

        def _worker() -> None:
            try:
                _update_job(job, 5.0, "解码并重采样音频...")
                try:
                    audio, sr = load_audio(raw, target_sr=TARGET_SR)
                except Exception as exc:
                    raise ValueError(
                        f"Could not decode audio file ({filename}). "
                        f"Supported formats: WAV, FLAC, OGG, MP3. Error: {exc}"
                    ) from exc

                result = analyze_samples(
                    audio,
                    sr=sr,
                    params=cls_params,
                    progress_cb=lambda frac, st: _update_job(job, 12.0 + 82.0 * frac, st),
                )
                _update_job(job, 96.0, "编码播放音频 (WAV)...")
                wav_bytes = audio_to_wav_bytes(audio, sr=sr)
                session_id = _store_session(filename, wav_bytes, result)
                with lock:
                    job.progress = 100.0
                    job.stage = "完成"
                    job.status = "done"
                    job.result = {
                        "session_id": session_id,
                        "filename": filename,
                        "audio_url": f"/api/sessions/{session_id}/audio",
                        "analysis": result.to_dict(),
                    }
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

    @app.get("/api/sessions/{session_id}/audio")
    async def get_session_audio(session_id: str) -> Response:
        entry = sessions.get(session_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Session not found or expired.")
        return Response(content=entry.wav_bytes, media_type="audio/wav")

    return app


app = create_app()
