from __future__ import annotations

import pytest

from subgen.ffmpeg import FFMPEG_INSTALL_HINT, FFmpegNotFoundError, resolve_ffmpeg


def test_resolve_ffmpeg_missing_explicit_path() -> None:
    with pytest.raises(FFmpegNotFoundError, match="not found"):
        resolve_ffmpeg("C:/definitely/missing/ffmpeg.exe")


def test_resolve_ffmpeg_missing_from_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("subgen.ffmpeg.shutil.which", lambda _name: None)
    with pytest.raises(FFmpegNotFoundError) as exc_info:
        resolve_ffmpeg(None)
    assert FFMPEG_INSTALL_HINT in str(exc_info.value)
