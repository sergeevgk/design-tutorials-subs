"""ffmpeg resolution, audio extraction, and optional soft-subtitle extraction."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

FFMPEG_INSTALL_HINT = (
    "ffmpeg was not found on PATH. Install it on Windows with:\n"
    "  winget install Gyan.FFmpeg\n"
    "Or set `ffmpeg_path` under [defaults] in config.toml."
)


class FFmpegNotFoundError(RuntimeError):
    """Raised when ffmpeg cannot be located."""


def resolve_ffmpeg(ffmpeg_path: str | None = None) -> str:
    """Return an executable path for ffmpeg or raise with an install hint."""
    if ffmpeg_path:
        candidate = Path(ffmpeg_path)
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(ffmpeg_path)
        if found:
            return found
        raise FFmpegNotFoundError(f"Configured ffmpeg_path not found: {ffmpeg_path}")

    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FFmpegNotFoundError(FFMPEG_INSTALL_HINT)


def extract_audio(video_path: Path, output_wav: Path, *, ffmpeg_bin: str) -> Path:
    """Extract mono 16 kHz PCM WAV audio suitable for Whisper-family ASR."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed for {video_path}:\n{proc.stderr}")
    return output_wav


def extract_soft_subs(video_path: Path, output_srt: Path, *, ffmpeg_bin: str) -> Path | None:
    """Best-effort extraction of the first embedded subtitle stream as reference.

    Returns None when the media container has no extractable subtitle stream.
    """
    output_srt.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-map",
        "0:s:0",
        str(output_srt),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_srt.exists() or output_srt.stat().st_size == 0:
        if output_srt.exists():
            output_srt.unlink()
        return None
    return output_srt
