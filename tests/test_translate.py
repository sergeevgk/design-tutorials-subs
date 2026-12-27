from __future__ import annotations

import json
from pathlib import Path

from subgen.llm import LLMResponse
from subgen.models import Segment, UsageStats
from subgen.translate import (
    build_system_prompt,
    parse_json_object,
    translate_chunk,
    translate_segments,
)


class _FlakyChunkLLM:
    """Drops ID 1 when asked for multiple segments, succeeds per single segment."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        self.calls += 1
        target_ids: list[int] = []
        in_targets = False
        for line in user_prompt.splitlines():
            stripped = line.strip()
            if stripped == "TRANSLATE:":
                in_targets = True
                continue
            if stripped.startswith("CONTEXT"):
                in_targets = False
                continue
            if in_targets and stripped.startswith("["):
                seg_id = int(stripped[1 : stripped.index("]")])
                target_ids.append(seg_id)

        if len(target_ids) > 1:
            # Simulate missing ID on the multi-segment response.
            content = json.dumps({str(target_ids[0]): f"Line {target_ids[0]}"})
        else:
            seg_id = target_ids[0]
            content = f"```json\n{json.dumps({str(seg_id): f'Line {seg_id}'})}\n```"
        return LLMResponse(
            content=content,
            usage=UsageStats(prompt_tokens=10, completion_tokens=5, requests=1, wall_seconds=0.1),
        )


def test_parse_json_object_fenced() -> None:
    raw = 'Here is the result:\n```json\n{"0": "Hello", "2": "World"}\n```'
    assert parse_json_object(raw) == {0: "Hello", 2: "World"}


def test_parse_json_object_ndjson_with_broken_line() -> None:
    raw = (
        '{"61": "I plan to use this texture"}\n'
        '{"62": "Missing closing brace"\n'
        '{"63": "First, we need the correct blend mode"}'
    )
    assert parse_json_object(raw) == {
        61: "I plan to use this texture",
        62: "Missing closing brace",
        63: "First, we need the correct blend mode",
    }


def test_parse_json_object_bracket_fallback() -> None:
    assert parse_json_object("[320] That's all.") == {320: "That's all."}


def test_optional_glossary_only_injects_matched_terms() -> None:
    prompt = build_system_prompt(
        domain_prompt="Unreal Engine 5",
        glossary={"蓝图": "Blueprint", "材质": "Material"},
        window_text="打开蓝图编辑器",
    )
    assert "Unreal Engine 5" in prompt
    assert "蓝图 -> Blueprint" in prompt
    assert "材质 -> Material" not in prompt


def test_translate_chunk_splits_on_missing_id() -> None:
    llm = _FlakyChunkLLM()
    targets = [
        Segment(id=0, start=0.0, end=1.0, text="a"),
        Segment(id=1, start=1.0, end=2.0, text="b"),
    ]
    out, usage = translate_chunk(llm, before=[], targets=targets, after=[])
    assert [(x.id, x.en) for x in out] == [(0, "Line 0"), (1, "Line 1")]
    assert llm.calls == 3
    assert usage.requests == 3


def test_translate_segments_resumes_from_jsonl(tmp_path: Path) -> None:
    checkpoint = tmp_path / "translate_en.chunks.jsonl"
    checkpoint.write_text(json.dumps({"id": 0, "en": "Cached line 0"}) + "\n", encoding="utf-8")

    llm = _FlakyChunkLLM()
    segments = [
        Segment(id=0, start=0.0, end=1.0, text="a"),
        Segment(id=1, start=1.0, end=2.0, text="b"),
    ]
    out, usage = translate_segments(segments, llm, checkpoint_path=checkpoint, chunk_size=2)
    assert [(x.id, x.en) for x in out] == [(0, "Cached line 0"), (1, "Line 1")]
    assert usage.requests == 1
