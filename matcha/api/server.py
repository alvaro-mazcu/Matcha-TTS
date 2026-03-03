from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from typing import Any, Protocol

import anyio
import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool


class TTSEngineProtocol(Protocol):
    sample_rate: int
    loaded: bool
    model_name: str
    device: Any

    def load(self) -> None: ...

    def warmup(self) -> None: ...

    def synthesise(
        self,
        text: str,
        steps: int | None = None,
        temperature: float | None = None,
        speaking_rate: float | None = None,
        speaker_id: int | None = None,
        denoiser_strength: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]: ...


class TTSRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=2_000)
    steps: int | None = Field(default=None, ge=1, le=100)
    temperature: float | None = Field(default=None, ge=0)
    speaking_rate: float | None = Field(default=None, gt=0)
    speaker_id: int | None = Field(default=None, ge=0)
    denoiser_strength: float | None = Field(default=None, ge=0)
    response_format: str = Field(default="wav")

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("text must not be empty")
        return trimmed

    @field_validator("response_format")
    @classmethod
    def validate_response_format(cls, value: str) -> str:
        allowed = {"wav", "pcm_s16le"}
        if value not in allowed:
            raise ValueError(f"response_format must be one of {sorted(allowed)}")
        return value


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def create_app(
    engine: TTSEngineProtocol | None = None,
    max_in_flight: int | None = None,
    reject_when_busy: bool | None = None,
) -> FastAPI:
    if engine is None:
        from matcha.api.engine import MatchaTTSEngine

        app_engine: TTSEngineProtocol = MatchaTTSEngine()
        auto_load = True
    else:
        app_engine = engine
        auto_load = False

    if max_in_flight is None:
        max_in_flight = int(os.getenv("MATCHA_API_MAX_IN_FLIGHT", "1"))
    if max_in_flight <= 0:
        raise ValueError("max_in_flight must be > 0")

    if reject_when_busy is None:
        reject_when_busy = _parse_bool(os.getenv("MATCHA_API_REJECT_WHEN_BUSY"), default=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.tts_engine = app_engine
        if auto_load:
            app_engine.load()
            app_engine.warmup()
        yield

    app = FastAPI(
        title="Matcha-TTS API",
        version="1.0.0",
        description="Low-latency text-to-speech service for Matcha-TTS",
        lifespan=lifespan,
    )
    app.state.tts_engine = app_engine
    app.state.inflight_limiter = anyio.CapacityLimiter(total_tokens=max_in_flight)
    app.state.reject_when_busy = reject_when_busy

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        if not app.state.tts_engine.loaded:
            raise HTTPException(status_code=503, detail="TTS engine is not ready")
        return {"status": "ready"}

    @app.post(
        "/v1/tts",
        response_class=Response,
        responses={
            200: {"content": {"audio/wav": {}, "application/octet-stream": {}}},
            429: {"description": "Replica is busy"},
        },
    )
    async def text_to_speech(payload: TTSRequest) -> Response:
        tts_engine: TTSEngineProtocol = app.state.tts_engine
        if not tts_engine.loaded:
            raise HTTPException(status_code=503, detail="TTS engine is not ready")

        limiter = app.state.inflight_limiter
        acquired = False
        if app.state.reject_when_busy:
            try:
                limiter.acquire_nowait()
                acquired = True
            except anyio.WouldBlock as exc:
                raise HTTPException(status_code=429, detail="Replica is busy, retry on another replica") from exc
        else:
            await limiter.acquire()
            acquired = True

        try:
            audio, metadata = await run_in_threadpool(
                tts_engine.synthesise,
                payload.text,
                payload.steps,
                payload.temperature,
                payload.speaking_rate,
                payload.speaker_id,
                payload.denoiser_strength,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - guard for operational issues
            raise HTTPException(status_code=500, detail="Audio synthesis failed") from exc
        finally:
            if acquired:
                limiter.release()

        headers = {
            "X-Matcha-RTF": f"{metadata['matcha_rtf']:.4f}",
            "X-Total-RTF": f"{metadata['total_rtf']:.4f}",
            "X-Inference-Ms": f"{metadata['inference_seconds'] * 1000:.2f}",
            "X-Audio-Ms": f"{metadata['audio_seconds'] * 1000:.2f}",
            "X-Model": metadata["model"],
            "X-Device": metadata["device"],
            "X-Sample-Rate": str(tts_engine.sample_rate),
            "X-Audio-Encoding": payload.response_format,
        }
        if payload.response_format == "pcm_s16le":
            return Response(content=_to_pcm16le_bytes(audio), media_type="application/octet-stream", headers=headers)

        wav_bytes = _to_wav_bytes(audio, tts_engine.sample_rate)
        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)

    return app


def _to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _to_pcm16le_bytes(audio: np.ndarray) -> bytes:
    pcm = np.clip(audio, -1.0, 1.0)
    return (pcm * 32767.0).astype("<i2").tobytes()


def run() -> None:
    import uvicorn

    host = os.getenv("MATCHA_API_HOST", "0.0.0.0")
    port = int(os.getenv("MATCHA_API_PORT", "8001"))
    log_level = os.getenv("MATCHA_API_LOG_LEVEL", "info")
    uvicorn.run(
        "matcha.api.server:create_default_app",
        factory=True,
        host=host,
        port=port,
        workers=1,
        log_level=log_level,
    )


def create_default_app() -> FastAPI:
    return create_app()


if __name__ == "__main__":
    run()
