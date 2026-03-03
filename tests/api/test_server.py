from __future__ import annotations

import anyio
import numpy as np
from fastapi.testclient import TestClient

from matcha.api.server import create_app


class FakeEngine:
    sample_rate = 22050
    loaded = True
    model_name = "fake_model"
    device = "cpu"

    def load(self) -> None:
        self.loaded = True

    def warmup(self) -> None:
        self.loaded = True

    def synthesise(
        self,
        text: str,
        steps: int | None = None,
        temperature: float | None = None,
        speaking_rate: float | None = None,
        speaker_id: int | None = None,
        denoiser_strength: float | None = None,
    ):
        del text, steps, temperature, speaking_rate, speaker_id, denoiser_strength
        audio = np.zeros(2205, dtype=np.float32)
        metadata = {
            "matcha_rtf": 0.123,
            "total_rtf": 0.234,
            "inference_seconds": 0.05,
            "audio_seconds": 0.1,
            "model": self.model_name,
            "device": str(self.device),
        }
        return audio, metadata


class NotReadyEngine(FakeEngine):
    loaded = False


def test_health_and_ready_endpoints():
    client = TestClient(create_app(engine=FakeEngine()))

    health_response = client.get("/healthz")
    ready_response = client.get("/readyz")

    assert health_response.status_code == 200
    assert health_response.json() == {"status": "ok"}
    assert ready_response.status_code == 200
    assert ready_response.json() == {"status": "ready"}


def test_tts_returns_wav_audio():
    client = TestClient(create_app(engine=FakeEngine()))
    response = client.post("/v1/tts", json={"text": "hello world"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["x-audio-encoding"] == "wav"
    assert response.headers["x-sample-rate"] == "22050"
    assert response.headers["x-model"] == "fake_model"
    assert response.headers["x-device"] == "cpu"
    assert "x-total-rtf" in response.headers
    assert len(response.content) > 44  # wav header size


def test_tts_returns_raw_pcm_audio():
    client = TestClient(create_app(engine=FakeEngine()))
    response = client.post("/v1/tts", json={"text": "hello world", "response_format": "pcm_s16le"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["x-audio-encoding"] == "pcm_s16le"
    assert response.headers["x-sample-rate"] == "22050"
    assert len(response.content) == 2205 * 2  # int16 mono samples


def test_tts_rejects_blank_text():
    client = TestClient(create_app(engine=FakeEngine()))
    response = client.post("/v1/tts", json={"text": "   "})
    assert response.status_code == 422


def test_tts_rejects_when_engine_not_ready():
    client = TestClient(create_app(engine=NotReadyEngine()))
    response = client.post("/v1/tts", json={"text": "hello world"})
    assert response.status_code == 503


def test_tts_rejects_when_replica_is_busy():
    app = create_app(engine=FakeEngine(), max_in_flight=1, reject_when_busy=True)

    class BusyLimiter:
        def acquire_nowait(self):
            raise anyio.WouldBlock

        async def acquire(self):
            return None

        def release(self):
            return None

    app.state.inflight_limiter = BusyLimiter()
    client = TestClient(app)
    response = client.post("/v1/tts", json={"text": "hello world"})
    assert response.status_code == 429
