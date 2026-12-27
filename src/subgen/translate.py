"""Context-windowed CJK -> EN translation with immutable segment IDs."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from subgen.llm import LLMClient
from subgen.models import Segment, TranslatedSegment, UsageStats

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_KV_LINE_RE = re.compile(r'"(\d+)"\s*:\s*"((?:[^"\\]|\\.)*)"')
_BRACKET_LINE_RE = re.compile(r"^\[(\d+)\]\s+(.+)$")

BASE_SYSTEM_PROMPT = (
    "You are an expert technical subtitle translator. "
    "Translate each line under TRANSLATE: into concise, natural English subtitles. "
    "Use CONTEXT lines only for understanding; do NOT translate them. "
    "Return ONLY a JSON object mapping each target segment ID (as a string) to its English text, "
    'e.g. {"0": "Open the Details panel."}. Keep every ID present and unchanged.'
)


def load_optional_glossary(path: str | None) -> dict[str, str]:
    """Load an optional TOML glossary mapping source/misheard terms to canonical English."""
    if not path:
        return {}
    glossary_file = Path(path)
    if not glossary_file.exists():
        raise FileNotFoundError(f"Glossary file not found: {glossary_file}")
    with glossary_file.open("rb") as fh:
        raw = tomllib.load(fh)
    terms = raw.get("terms", raw)
    if not isinstance(terms, dict):
        raise ValueError(f"Glossary must contain a TOML table of terms: {glossary_file}")
    return {str(k): str(v) for k, v in terms.items()}


def build_system_prompt(
    *,
    domain_prompt: str | None = None,
    glossary: dict[str, str] | None = None,
    window_text: str = "",
) -> str:
    """Assemble the system prompt with optional domain instructions and matched glossary terms."""
    parts = [BASE_SYSTEM_PROMPT]
    if domain_prompt:
        parts.append(f"Domain context: {domain_prompt.strip()}")
    if glossary:
        matched = {k: v for k, v in glossary.items() if k in window_text}
        if matched:
            lines = [f"- {src} -> {dst}" for src, dst in sorted(matched.items())]
            parts.append("Optional terminology hints:\n" + "\n".join(lines))
    return "\n\n".join(parts)


def build_user_prompt(
    *,
    before: list[Segment],
    targets: list[Segment],
    after: list[Segment],
) -> str:
    """Render overlapping context windows with immutable [id] anchors."""
    sections: list[str] = []
    if before:
        sections.append("CONTEXT BEFORE:")
        sections.extend(f"[{s.id}] {s.text}" for s in before)
    sections.append("TRANSLATE:")
    sections.extend(f"[{s.id}] {s.text}" for s in targets)
    if after:
        sections.append("CONTEXT AFTER:")
        sections.extend(f"[{s.id}] {s.text}" for s in after)
    return "\n".join(sections)


def _parse_ndjson_or_kv_lines(text: str) -> dict[int, str]:
    """Fallback parser for small local LLMs emitting one JSON object per line."""
    result: dict[int, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                for key, val in obj.items():
                    if isinstance(val, str):
                        result[int(key)] = val.strip()
                continue
        except (ValueError, json.JSONDecodeError):
            pass
        match = _KV_LINE_RE.search(stripped)
        if match:
            seg_id = int(match.group(1))
            try:
                decoded = json.loads(f'"{match.group(2)}"')
                if isinstance(decoded, str):
                    result[seg_id] = decoded.strip()
            except json.JSONDecodeError:
                result[seg_id] = match.group(2).strip()
            continue
        bracket = _BRACKET_LINE_RE.match(stripped)
        if bracket:
            result[int(bracket.group(1))] = bracket.group(2).strip()
    return result


def parse_json_object(raw: str) -> dict[int, str]:
    """Parse strict JSON, fenced ```json```, or NDJSON lines into {segment_id: english_text}."""
    text = raw.strip()
    candidate = text
    match = _FENCED_JSON_RE.search(text)
    if match:
        candidate = match.group(1).strip()
    elif not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            result: dict[int, str] = {}
            for key, val in parsed.items():
                seg_id = int(key)
                if not isinstance(val, str):
                    raise ValueError(f"Translation for ID {seg_id} must be a string")
                result[seg_id] = val.strip()
            return result
    except (ValueError, json.JSONDecodeError):
        pass

    fallback = _parse_ndjson_or_kv_lines(text)
    if fallback:
        return fallback
    raise ValueError("Expected JSON object mapping segment IDs to English strings")


def translate_chunk(
    llm: LLMClient,
    *,
    before: list[Segment],
    targets: list[Segment],
    after: list[Segment],
    domain_prompt: str | None = None,
    glossary: dict[str, str] | None = None,
) -> tuple[list[TranslatedSegment], UsageStats]:
    """Translate one chunk, splitting recursively if IDs are missing or JSON is invalid."""
    window_text = "\n".join(s.text for s in (*before, *targets, *after))
    system_prompt = build_system_prompt(
        domain_prompt=domain_prompt,
        glossary=glossary,
        window_text=window_text,
    )
    user_prompt = build_user_prompt(before=before, targets=targets, after=after)

    expected_ids = [s.id for s in targets]
    resp = llm.complete(system_prompt=system_prompt, user_prompt=user_prompt)
    total_usage = UsageStats(
        prompt_tokens=resp.usage.prompt_tokens,
        completion_tokens=resp.usage.completion_tokens,
        requests=resp.usage.requests,
        wall_seconds=resp.usage.wall_seconds,
    )

    try:
        mapping = parse_json_object(resp.content)
        missing = [seg_id for seg_id in expected_ids if seg_id not in mapping]
        if not missing:
            return [TranslatedSegment(id=seg_id, en=mapping[seg_id]) for seg_id in expected_ids], (
                total_usage
            )
    except (ValueError, json.JSONDecodeError):
        pass

    # If a multi-segment chunk failed validation, split it in half and retry each half.
    if len(targets) > 1:
        mid = len(targets) // 2
        left_out, left_usage = translate_chunk(
            llm,
            before=before,
            targets=targets[:mid],
            after=targets[mid:] + after,
            domain_prompt=domain_prompt,
            glossary=glossary,
        )
        right_out, right_usage = translate_chunk(
            llm,
            before=before + targets[:mid],
            targets=targets[mid:],
            after=after,
            domain_prompt=domain_prompt,
            glossary=glossary,
        )
        total_usage.add(left_usage)
        total_usage.add(right_usage)
        return left_out + right_out, total_usage

    raise ValueError(
        f"Failed to parse valid translation JSON for segment {targets[0].id}: {resp.content!r}"
    )


def load_chunk_checkpoint(jsonl_path: Path) -> dict[int, TranslatedSegment]:
    """Load already-translated segment IDs from a JSONL checkpoint file."""
    if not jsonl_path.exists():
        return {}
    done: dict[int, TranslatedSegment] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rec = TranslatedSegment.from_dict(json.loads(stripped))
            done[rec.id] = rec
    return done


def translate_segments(
    segments: list[Segment],
    llm: LLMClient,
    *,
    checkpoint_path: Path,
    chunk_size: int = 20,
    context_before: int = 3,
    context_after: int = 2,
    domain_prompt: str | None = None,
    glossary: dict[str, str] | None = None,
) -> tuple[list[TranslatedSegment], UsageStats]:
    """Translate all segments in overlapping windows, appending progress to JSONL."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_chunk_checkpoint(checkpoint_path)
    usage = UsageStats()

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    with checkpoint_path.open("a", encoding="utf-8") as fh:
        for start in range(0, len(segments), chunk_size):
            targets = segments[start : start + chunk_size]
            pending = [s for s in targets if s.id not in completed]
            if not pending:
                continue
            before = segments[max(0, start - context_before) : start]
            after = segments[start + chunk_size : start + chunk_size + context_after]
            translated, chunk_usage = translate_chunk(
                llm,
                before=before,
                targets=pending,
                after=after,
                domain_prompt=domain_prompt,
                glossary=glossary,
            )
            usage.add(chunk_usage)
            for item in translated:
                completed[item.id] = item
                fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()

    ordered = [completed[s.id] for s in segments]
    return ordered, usage
