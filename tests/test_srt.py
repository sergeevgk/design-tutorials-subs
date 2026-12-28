from __future__ import annotations

from subgen.models import Segment, TranslatedSegment
from subgen.srt import chars_per_second, format_timestamp, render_srt, wrap_subtitle_text


def test_format_timestamp() -> None:
    assert format_timestamp(0.0) == "00:00:00,000"
    assert format_timestamp(61.234) == "00:01:01,234"
    assert format_timestamp(3661.5) == "01:01:01,500"
    assert format_timestamp(-1.0) == "00:00:00,000"


def test_wrap_subtitle_text_preserves_words() -> None:
    text = "Open the Details panel and change the Mobility setting to Movable right now."
    wrapped = wrap_subtitle_text(text, max_line_length=30, max_lines=2)
    lines = wrapped.splitlines()
    assert len(lines) == 2
    assert " ".join(lines) == text


def test_render_srt_and_cps() -> None:
    segments = [
        Segment(id=0, start=0.0, end=2.0, text="一"),
        Segment(id=1, start=2.0, end=4.5, text="二"),
    ]
    translations = [
        TranslatedSegment(id=0, en="Open Details panel."),
        TranslatedSegment(id=1, en="Add an Event Tick node."),
    ]
    srt = render_srt(segments, translations, max_line_length=42, max_lines=2)
    assert "1\n00:00:00,000 --> 00:00:02,000\nOpen Details panel." in srt
    assert "2\n00:00:02,000 --> 00:00:04,500\nAdd an Event Tick node." in srt
    assert chars_per_second("1234567890", 0.0, 2.0) == 5.0
