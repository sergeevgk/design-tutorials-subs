"""Label-free evaluation metrics and disagreement-focused A/B diff reports."""

from __future__ import annotations

from dataclasses import dataclass

from subgen.models import Segment, TranslatedSegment, UsageStats
from subgen.srt import chars_per_second, format_timestamp, wrap_subtitle_text


@dataclass(frozen=True)
class EvalMetrics:
    """Reference-free subtitle quality and telemetry summary for a run."""

    cue_count: int
    empty_cues: int
    duplicate_cues: int
    max_cps: float
    avg_cps: float
    over_line_limit: int
    usage: UsageStats


def compute_metrics(
    segments: list[Segment],
    translations: list[TranslatedSegment],
    usage: UsageStats,
    *,
    max_line_length: int = 42,
    max_lines: int = 2,
) -> EvalMetrics:
    """Compute automated reference-free checks without requiring CJK ground truth."""
    by_id = {t.id: t.en.strip() for t in translations}
    empty = 0
    duplicates = 0
    over_limit = 0
    cps_values: list[float] = []
    prev_text = ""

    for seg in segments:
        text = by_id.get(seg.id, "")
        if not text:
            empty += 1
        elif text == prev_text:
            duplicates += 1
        prev_text = text

        cps_values.append(chars_per_second(text, seg.start, seg.end))
        wrapped = wrap_subtitle_text(text, max_line_length=max_line_length, max_lines=max_lines)
        if any(len(line) > max_line_length for line in wrapped.splitlines()):
            over_limit += 1

    avg_cps = sum(cps_values) / len(cps_values) if cps_values else 0.0
    max_cps = max(cps_values) if cps_values else 0.0
    return EvalMetrics(
        cue_count=len(segments),
        empty_cues=empty,
        duplicate_cues=duplicates,
        max_cps=round(max_cps, 2),
        avg_cps=round(avg_cps, 2),
        over_line_limit=over_limit,
        usage=usage,
    )


def render_ab_report(
    *,
    clip_name: str,
    profile_a: str,
    profile_b: str,
    segments: list[Segment],
    trans_a: list[TranslatedSegment],
    trans_b: list[TranslatedSegment],
    metrics_a: EvalMetrics,
    metrics_b: EvalMetrics,
) -> str:
    """Render a Markdown report highlighting only cues where profile A and B disagree."""
    map_a = {t.id: t.en.strip() for t in trans_a}
    map_b = {t.id: t.en.strip() for t in trans_b}

    lines = [
        f"# Eval Report: {clip_name}",
        "",
        f"Comparing **`{profile_a}`** vs **`{profile_b}`** (label-free, disagreement-focused).",
        "",
        "## Metrics Summary",
        "",
        f"| Metric | `{profile_a}` | `{profile_b}` |",
        "| --- | ---: | ---: |",
        f"| Cues | {metrics_a.cue_count} | {metrics_b.cue_count} |",
        f"| Empty cues | {metrics_a.empty_cues} | {metrics_b.empty_cues} |",
        f"| Duplicate adjacent cues | {metrics_a.duplicate_cues} | {metrics_b.duplicate_cues} |",
        f"| Avg CPS | {metrics_a.avg_cps:.2f} | {metrics_b.avg_cps:.2f} |",
        f"| Max CPS | {metrics_a.max_cps:.2f} | {metrics_b.max_cps:.2f} |",
        f"| Lines > max length | {metrics_a.over_line_limit} | {metrics_b.over_line_limit} |",
        f"| Requests | {metrics_a.usage.requests} | {metrics_b.usage.requests} |",
        f"| Prompt tokens | {metrics_a.usage.prompt_tokens} | {metrics_b.usage.prompt_tokens} |",
        f"| Completion tokens | {metrics_a.usage.completion_tokens} "
        f"| {metrics_b.usage.completion_tokens} |",
        f"| LLM wall seconds | {metrics_a.usage.wall_seconds:.2f} "
        f"| {metrics_b.usage.wall_seconds:.2f} |",
        "",
        "## Disagreements",
        "",
    ]

    diffs = 0
    for seg in segments:
        text_a = map_a.get(seg.id, "")
        text_b = map_b.get(seg.id, "")
        if text_a != text_b:
            diffs += 1
            start_ts = format_timestamp(seg.start)
            end_ts = format_timestamp(seg.end)
            lines.append(f"### [{seg.id}] {start_ts} --> {end_ts}")
            lines.append(f"- **A (`{profile_a}`):** {text_a or '*(empty)*'}")
            lines.append(f"- **B (`{profile_b}`):** {text_b or '*(empty)*'}")
            lines.append("")

    if diffs == 0:
        lines.append("No disagreements found between the two profiles.")
        lines.append("")

    return "\n".join(lines)
