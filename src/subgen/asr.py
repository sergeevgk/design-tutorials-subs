"""Pluggable ASR provider protocol and baseline adapters."""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path
from typing import Protocol

from subgen.config import ProfileConfig
from subgen.models import Segment


class ASRProvider(Protocol):
    """Speech-to-text provider returning timestamped segments."""

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> list[Segment]: ...


class MockASRProvider:
    """Deterministic mock ASR provider for local dev, tests, and CI."""

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> list[Segment]:
        del audio_path, language
        return [
            Segment(id=0, start=0.0, end=3.2, text="打开 Details 面板，找到 Mobility 属性。"),
            Segment(
                id=1,
                start=3.2,
                end=6.5,
                text="添加一个 Event Tick 节点并连接到 Print String。",
            ),
            Segment(id=2, start=6.5, end=10.0, text="点击 Compile 保存蓝图。"),
        ]


def _load_wav_float32(audio_path: Path) -> object:
    """Load mono 16 kHz pcm_s16le WAV via stdlib wave, bypassing PyAV decode_audio."""
    import numpy as np

    with wave.open(str(audio_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
            raise ValueError(
                f"Expected mono 16 kHz pcm_s16le WAV, got "
                f"{wf.getnchannels()}ch {wf.getsampwidth() * 8}-bit {wf.getframerate()}Hz"
            )
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _register_nvidia_dll_dirs() -> None:
    """Expose pip-installed NVIDIA CUDA DLL folders (e.g. nvidia-cublas-cu12) on Windows."""
    if sys.platform != "win32":
        return
    added: list[str] = []
    for entry in sys.path:
        nvidia_root = Path(entry) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for bin_dir in nvidia_root.glob("*/bin"):
            if bin_dir.is_dir():
                bin_str = str(bin_dir)
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(bin_str)
                added.append(bin_str)
    if added:
        current_path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join([*added, current_path])


class FasterWhisperProvider:
    """Baseline faster-whisper adapter with optional Silero VAD filtering."""

    def __init__(
        self,
        *,
        model_name: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        vad_filter: bool = True,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._compute_type = compute_type
        self._vad_filter = vad_filter
        self._model: object | None = None

    def _load_model(self) -> object:
        if self._model is not None:
            return self._model
        _register_nvidia_dll_dirs()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install it with: uv sync --extra asr"
            ) from exc
        self._model = WhisperModel(
            self._model_name,
            device=self._device,
            compute_type=self._compute_type,
        )
        return self._model

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> list[Segment]:
        model = self._load_model()
        audio = _load_wav_float32(audio_path)
        raw_segments, _info = model.transcribe(  # type: ignore[attr-defined]
            audio,
            language=language,
            vad_filter=self._vad_filter,
        )
        segments: list[Segment] = []
        for idx, seg in enumerate(raw_segments):
            text = str(seg.text).strip()
            if not text:
                continue
            segments.append(
                Segment(
                    id=idx,
                    start=float(seg.start),
                    end=float(seg.end),
                    text=text,
                )
            )
        return segments


def build_asr_provider(profile: ProfileConfig) -> ASRProvider:
    """Instantiate the configured ASR provider for a profile."""
    if profile.asr_backend == "mock":
        return MockASRProvider()
    if profile.asr_backend == "faster-whisper":
        return FasterWhisperProvider(
            model_name=profile.asr_model,
            device=profile.asr_device,
            compute_type=profile.asr_compute_type,
            vad_filter=profile.vad_filter,
        )
    raise ValueError(f"Unsupported asr_backend: {profile.asr_backend!r}")
