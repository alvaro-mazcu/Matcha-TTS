from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager
from typing import Any, Protocol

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

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("text must not be empty")
        return trimmed


def create_app(engine: TTSEngineProtocol | None = None) -> FastAPI:
    if engine is None:
        from matcha.api.engine import MatchaTTSEngine

        app_engine: TTSEngineProtocol = MatchaTTSEngine()
        auto_load = True
    else:
        app_engine = engine
        auto_load = False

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
        responses={200: {"content": {"audio/wav": {}}}},
    )
    async def text_to_speech(payload: TTSRequest) -> Response:
        tts_engine: TTSEngineProtocol = app.state.tts_engine
        if not tts_engine.loaded:
            raise HTTPException(status_code=503, detail="TTS engine is not ready")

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

        wav_bytes = _to_wav_bytes(audio, tts_engine.sample_rate)
        headers = {
            "X-Matcha-RTF": f"{metadata['matcha_rtf']:.4f}",
            "X-Total-RTF": f"{metadata['total_rtf']:.4f}",
            "X-Inference-Ms": f"{metadata['inference_seconds'] * 1000:.2f}",
            "X-Audio-Ms": f"{metadata['audio_seconds'] * 1000:.2f}",
            "X-Model": metadata["model"],
            "X-Device": metadata["device"],
        }
        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)

    return app


def _to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()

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
