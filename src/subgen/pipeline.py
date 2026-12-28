"""Filesystem-checkpointed batch pipeline (audio -> ASR -> EN -> .en.srt)."""

from __future__ import annotations

import gc
import json
from pathlib import Path

from subgen.asr import build_asr_provider
from subgen.config import AppConfig, ProfileConfig
from subgen.ffmpeg import extract_audio, extract_soft_subs, resolve_ffmpeg
from subgen.llm import build_llm_client
from subgen.models import BatchItemResult, Segment, UsageStats
from subgen.srt import render_srt
from subgen.translate import load_optional_glossary, translate_segments

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".wav", ".flac", ".mp3"}
VALID_STAGES = {"audio", "asr", "translate", "export"}


def discover_inputs(input_path: Path) -> list[Path]:
    """Return a sorted list of input media files from a file or directory."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = [
            p
            for p in sorted(input_path.iterdir())
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ]
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def work_dir_for(video_path: Path, base_work_dir: Path, profile_name: str) -> Path:
    """Return the simple human-inspectable work directory for a video/profile."""
    return base_work_dir / profile_name / video_path.stem


def _save_segments(path: Path, segments: list[Segment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump([s.to_dict() for s in segments], fh, ensure_ascii=False, indent=2)


def _load_segments(path: Path) -> list[Segment]:
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [Segment.from_dict(item) for item in raw]


def _clear_forced_stage(work_dir: Path, force_stage: str | None) -> None:
    if not force_stage:
        return
    if force_stage not in VALID_STAGES:
        raise ValueError(f"Unknown stage {force_stage!r}. Choose from: {sorted(VALID_STAGES)}")
    stage_files = {
        "audio": [work_dir / "audio.wav"],
        "asr": [work_dir / "asr.segments.json"],
        "translate": [work_dir / "translate_en.chunks.jsonl"],
        "export": [],
    }
    for file_path in stage_files[force_stage]:
        if file_path.exists():
            file_path.unlink()


def process_video(
    video_path: Path,
    config: AppConfig,
    profile: ProfileConfig,
    *,
    output_dir: Path | None = None,
    force_stage: str | None = None,
) -> BatchItemResult:
    """Run all pipeline stages for one video with skip-if-exists checkpointing."""
    work_dir = work_dir_for(video_path, config.defaults.work_dir, profile.name)
    work_dir.mkdir(parents=True, exist_ok=True)
    _clear_forced_stage(work_dir, force_stage)

    audio_path = work_dir / "audio.wav"
    asr_path = work_dir / "asr.segments.json"
    translate_path = work_dir / "translate_en.chunks.jsonl"
    ref_subs_path = work_dir / "reference.soft.srt"

    target_dir = output_dir or video_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    output_srt = target_dir / f"{video_path.stem}.en.srt"

    # Stage 1: Audio prep (+ optional reference soft-sub extraction)
    if profile.asr_backend == "mock":
        if not audio_path.exists():
            audio_path.write_bytes(b"")
    elif not audio_path.exists():
        ffmpeg_bin = resolve_ffmpeg(config.defaults.ffmpeg_path)
        extract_audio(video_path, audio_path, ffmpeg_bin=ffmpeg_bin)
        if not ref_subs_path.exists():
            extract_soft_subs(video_path, ref_subs_path, ffmpeg_bin=ffmpeg_bin)

    # Stage 2: ASR
    if asr_path.exists():
        segments = _load_segments(asr_path)
    else:
        asr = build_asr_provider(profile)
        segments = asr.transcribe(audio_path, language=profile.language)
        _save_segments(asr_path, segments)
        # Release ASR model VRAM before Stage 3 calls a local LLM server.
        del asr
        gc.collect()

    # Stage 3: Translation (CJK -> EN)
    llm = build_llm_client(profile)
    glossary = load_optional_glossary(profile.glossary_path)
    translations, usage = translate_segments(
        segments,
        llm,
        checkpoint_path=translate_path,
        chunk_size=config.defaults.chunk_size,
        context_before=config.defaults.context_before,
        context_after=config.defaults.context_after,
        domain_prompt=profile.domain_prompt,
        glossary=glossary or None,
    )

    # Stage 4: Export .en.srt
    if force_stage == "export" or not output_srt.exists():
        srt_text = render_srt(
            segments,
            translations,
            max_line_length=config.defaults.max_line_length,
            max_lines=config.defaults.max_lines,
        )
        output_srt.write_text(srt_text, encoding="utf-8")

    return BatchItemResult(
        video_path=str(video_path),
        output_path=str(output_srt),
        ok=True,
        usage=usage,
    )


def run_batch(
    input_path: Path,
    config: AppConfig,
    profile: ProfileConfig,
    *,
    output_dir: Path | None = None,
    force_stage: str | None = None,
) -> list[BatchItemResult]:
    """Process one or more videos, isolating failures so overnight batches continue."""
    videos = discover_inputs(input_path)
    results: list[BatchItemResult] = []
    for video in videos:
        try:
            result = process_video(
                video,
                config,
                profile,
                output_dir=output_dir,
                force_stage=force_stage,
            )
            results.append(result)
        except Exception as exc:  # noqa: BLE001 - isolate per-video failures in batch mode
            results.append(
                BatchItemResult(
                    video_path=str(video),
                    output_path=None,
                    ok=False,
                    error=str(exc),
                    usage=UsageStats(),
                )
            )
    return results
