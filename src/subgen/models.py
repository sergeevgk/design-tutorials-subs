"""Core data models shared across pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Segment:
    """Immutable ASR segment anchor with start/end times in seconds."""

    id: int
    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Segment:
        seg_id = data["id"]
        start = data["start"]
        end = data["end"]
        text = data["text"]
        if (
            not isinstance(seg_id, int)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or not isinstance(text, str)
        ):
            raise ValueError(f"Invalid Segment record: {data!r}")
        return cls(id=seg_id, start=float(start), end=float(end), text=text)


@dataclass(frozen=True)
class TranslatedSegment:
    """English translation attached to an immutable ASR segment ID."""

    id: int
    en: str

    def to_dict(self) -> dict[str, object]:
        return {"id": self.id, "en": self.en}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TranslatedSegment:
        seg_id = data["id"]
        en = data["en"]
        if not isinstance(seg_id, int) or not isinstance(en, str):
            raise ValueError(f"Invalid TranslatedSegment record: {data!r}")
        return cls(id=seg_id, en=en)


@dataclass
class UsageStats:
    """Token and timing telemetry aggregated across LLM calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    wall_seconds: float = 0.0

    def add(self, other: UsageStats) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.requests += other.requests
        self.wall_seconds += other.wall_seconds


@dataclass(frozen=True)
class BatchItemResult:
    """Outcome for a single video inside a batch run."""

    video_path: str
    output_path: str | None
    ok: bool
    error: str | None = None
    usage: UsageStats = field(default_factory=UsageStats)
