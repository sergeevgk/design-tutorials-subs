"""Deterministic SRT formatting, line wrapping, and reading-speed helpers."""

from __future__ import annotations

import textwrap

from subgen.models import Segment, TranslatedSegment


def format_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp `HH:MM:SS,mmm`."""
    clamped = max(0.0, seconds)
    total_ms = round(clamped * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def wrap_subtitle_text(text: str, *, max_line_length: int = 42, max_lines: int = 2) -> str:
    """Wrap subtitle text cleanly without dropping words."""
    normalized = " ".join(text.split())
    if not normalized:
        return ""
    lines = textwrap.wrap(
        normalized,
        width=max_line_length,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if len(lines) <= max_lines:
        return "\n".join(lines)
    # Keep all words by folding overflow into the final line.
    kept = lines[: max_lines - 1]
    overflow = " ".join(lines[max_lines - 1 :])
    return "\n".join([*kept, overflow])


def render_srt(
    segments: list[Segment],
    translations: list[TranslatedSegment],
    *,
    max_line_length: int = 42,
    max_lines: int = 2,
) -> str:
    """Render immutable ASR segments + English translations as SRT text."""
    by_id = {t.id: t.en for t in translations}
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        text = wrap_subtitle_text(
            by_id.get(seg.id, ""),
            max_line_length=max_line_length,
            max_lines=max_lines,
        )
        start_ts = format_timestamp(seg.start)
        end_ts = format_timestamp(max(seg.end, seg.start + 0.001))
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def chars_per_second(text: str, start: float, end: float) -> float:
    """Compute reading speed (CPS) for a single cue."""
    duration = max(end - start, 0.001)
    return len(" ".join(text.split())) / duration
