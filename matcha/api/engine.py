from __future__ import annotations

import os
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

import numpy as np
import torch

from matcha.cli import (
    MATCHA_URLS,
    MULTISPEAKER_MODEL,
    SINGLESPEAKER_MODEL,
    VOCODER_URLS,
    assert_model_downloaded,
    get_device,
    load_matcha,
    load_vocoder,
    process_text,
    to_waveform,
)
from matcha.utils.utils import get_user_data_dir

SAMPLE_RATE = 22050


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_optional_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _parse_optional_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


@dataclass(frozen=True)
class EngineSettings:
    model: str = "matcha_ljspeech"
    checkpoint_path: str | None = None
    vocoder: str | None = None
    force_cpu: bool = False
    default_steps: int = 6
    default_temperature: float = 0.667
    default_speaking_rate: float | None = None
    default_speaker_id: int | None = None
    default_denoiser_strength: float = 0.00025
    warmup_enabled: bool = True
    warmup_text: str = "Warm up the TTS model."
    warmup_steps: int = 2

    @classmethod
    def from_env(cls) -> "EngineSettings":
        return cls(
            model=os.getenv("MATCHA_API_MODEL", "matcha_ljspeech"),
            checkpoint_path=os.getenv("MATCHA_API_CHECKPOINT_PATH"),
            vocoder=os.getenv("MATCHA_API_VOCODER"),
            force_cpu=_parse_bool(os.getenv("MATCHA_API_CPU"), default=False),
            default_steps=int(os.getenv("MATCHA_API_STEPS", "6")),
            default_temperature=float(os.getenv("MATCHA_API_TEMPERATURE", "0.667")),
            default_speaking_rate=_parse_optional_float(os.getenv("MATCHA_API_SPEAKING_RATE")),
            default_speaker_id=_parse_optional_int(os.getenv("MATCHA_API_SPEAKER_ID")),
            default_denoiser_strength=float(os.getenv("MATCHA_API_DENOISER_STRENGTH", "0.00025")),
            warmup_enabled=_parse_bool(os.getenv("MATCHA_API_WARMUP"), default=True),
            warmup_text=os.getenv("MATCHA_API_WARMUP_TEXT", "Warm up the TTS model."),
            warmup_steps=int(os.getenv("MATCHA_API_WARMUP_STEPS", "2")),
        )


class MatchaTTSEngine:
    def __init__(self, settings: EngineSettings | None = None):
        self.settings = settings or EngineSettings.from_env()
        self.sample_rate = SAMPLE_RATE
        self.model_name = self.settings.model
        self.device: torch.device | None = None
        self.model = None
        self.vocoder = None
        self.denoiser = None
        self._lock = Lock()
        self._loaded = False
        self._default_speaking_rate: float | None = None
        self._default_speaker_id: int | None = None
        self._speaker_range: tuple[int, int] | None = None
        self._vocoder_name: str | None = None

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        if self._loaded:
            return

        model_path, vocoder_name, vocoder_path = self._resolve_model_paths()

        self._set_runtime_defaults(vocoder_name)
        self.device = get_device(Namespace(cpu=self.settings.force_cpu))
        self.model = load_matcha(self.model_name, model_path, self.device)
        self.vocoder, self.denoiser = load_vocoder(vocoder_name, vocoder_path, self.device)
        self._loaded = True

    def warmup(self) -> None:
        if not self.settings.warmup_enabled:
            return
        self.synthesise(
            text=self.settings.warmup_text,
            steps=self.settings.warmup_steps,
            temperature=self.settings.default_temperature,
            speaking_rate=self._default_speaking_rate,
            speaker_id=self._default_speaker_id,
            denoiser_strength=self.settings.default_denoiser_strength,
        )

    def synthesise(
        self,
        text: str,
        steps: int | None = None,
        temperature: float | None = None,
        speaking_rate: float | None = None,
        speaker_id: int | None = None,
        denoiser_strength: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not self._loaded:
            raise RuntimeError("TTS engine has not been loaded")

        text = text.strip()
        if not text:
            raise ValueError("Text must not be empty")

        final_steps = steps if steps is not None else self.settings.default_steps
        final_temperature = temperature if temperature is not None else self.settings.default_temperature
        final_speaking_rate = speaking_rate if speaking_rate is not None else self._default_speaking_rate
        final_denoiser_strength = (
            denoiser_strength if denoiser_strength is not None else self.settings.default_denoiser_strength
        )
        final_speaker_id = self._resolve_speaker_id(speaker_id)

        if final_steps <= 0:
            raise ValueError("steps must be > 0")
        if final_temperature < 0:
            raise ValueError("temperature must be >= 0")
        if final_speaking_rate is None or final_speaking_rate <= 0:
            raise ValueError("speaking_rate must be > 0")
        if final_denoiser_strength < 0:
            raise ValueError("denoiser_strength must be >= 0")

        speaker_tensor = None
        if final_speaker_id is not None:
            speaker_tensor = torch.tensor([final_speaker_id], device=self.device, dtype=torch.long)

        with self._lock, torch.inference_mode():
            start = perf_counter()
            text_features = process_text(0, text, self.device)
            output = self.model.synthesise(
                text_features["x"],
                text_features["x_lengths"],
                n_timesteps=final_steps,
                temperature=final_temperature,
                spks=speaker_tensor,
                length_scale=final_speaking_rate,
            )
            waveform = to_waveform(
                output["mel"],
                self.vocoder,
                self.denoiser,
                denoiser_strength=final_denoiser_strength,
            )
            elapsed = perf_counter() - start

        audio = waveform.detach().cpu().numpy().astype(np.float32, copy=False)
        audio_seconds = audio.shape[-1] / self.sample_rate if audio.size else 0.0
        total_rtf = elapsed / audio_seconds if audio_seconds > 0 else float("inf")

        metadata: dict[str, Any] = {
            "model": self.model_name,
            "vocoder": self._vocoder_name,
            "device": str(self.device),
            "steps": final_steps,
            "temperature": final_temperature,
            "speaking_rate": final_speaking_rate,
            "speaker_id": final_speaker_id,
            "denoiser_strength": final_denoiser_strength,
            "sample_rate": self.sample_rate,
            "audio_seconds": audio_seconds,
            "inference_seconds": elapsed,
            "matcha_rtf": float(output["rtf"]),
            "total_rtf": float(total_rtf),
        }
        return audio, metadata

    def _resolve_model_paths(self) -> tuple[Path, str, Path]:
        cache_dir = get_user_data_dir()

        if self.settings.checkpoint_path:
            model_path = Path(self.settings.checkpoint_path).expanduser().resolve(strict=False)
            if not model_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {model_path}")
        else:
            if self.model_name not in MATCHA_URLS:
                raise ValueError(
                    f"Unknown model '{self.model_name}'. Expected one of: {', '.join(sorted(MATCHA_URLS.keys()))}"
                )
            model_path = cache_dir / f"{self.model_name}.ckpt"
            assert_model_downloaded(model_path, MATCHA_URLS[self.model_name])

        vocoder_name = self.settings.vocoder or self._infer_default_vocoder()
        if vocoder_name not in VOCODER_URLS:
            raise ValueError(
                f"Unknown vocoder '{vocoder_name}'. Expected one of: {', '.join(sorted(VOCODER_URLS.keys()))}"
            )
        vocoder_path = cache_dir / vocoder_name
        assert_model_downloaded(vocoder_path, VOCODER_URLS[vocoder_name])
        return model_path, vocoder_name, vocoder_path

    def _infer_default_vocoder(self) -> str:
        if self.model_name in SINGLESPEAKER_MODEL:
            return SINGLESPEAKER_MODEL[self.model_name]["vocoder"]
        if self.model_name in MULTISPEAKER_MODEL:
            return MULTISPEAKER_MODEL[self.model_name]["vocoder"]
        return "hifigan_univ_v1"

    def _set_runtime_defaults(self, vocoder_name: str) -> None:
        self._vocoder_name = vocoder_name

        if self.settings.default_speaking_rate is not None:
            self._default_speaking_rate = self.settings.default_speaking_rate
        elif self.model_name in SINGLESPEAKER_MODEL:
            self._default_speaking_rate = SINGLESPEAKER_MODEL[self.model_name]["speaking_rate"]
        elif self.model_name in MULTISPEAKER_MODEL:
            self._default_speaking_rate = MULTISPEAKER_MODEL[self.model_name]["speaking_rate"]
        else:
            self._default_speaking_rate = 1.0

        if self.model_name in MULTISPEAKER_MODEL:
            config = MULTISPEAKER_MODEL[self.model_name]
            self._speaker_range = config["spk_range"]
            if self.settings.default_speaker_id is not None:
                self._default_speaker_id = self.settings.default_speaker_id
            else:
                self._default_speaker_id = config["spk"]
        else:
            self._speaker_range = None
            self._default_speaker_id = None

    def _resolve_speaker_id(self, requested_speaker_id: int | None) -> int | None:
        if self._speaker_range is None:
            return None

        speaker_id = requested_speaker_id
        if speaker_id is None:
            speaker_id = self._default_speaker_id

        if speaker_id is None:
            return None

        lo, hi = self._speaker_range
        if speaker_id < lo or speaker_id > hi:
            raise ValueError(f"speaker_id must be between {lo} and {hi} for model '{self.model_name}'")
        return speaker_id

