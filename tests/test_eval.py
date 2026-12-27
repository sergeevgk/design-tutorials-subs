from __future__ import annotations

from subgen.eval import compute_metrics, render_ab_report
from subgen.models import Segment, TranslatedSegment, UsageStats


def test_eval_report_shows_only_disagreements() -> None:
    segments = [
        Segment(id=0, start=0.0, end=2.0, text="一"),
        Segment(id=1, start=2.0, end=4.0, text="二"),
    ]
    trans_a = [
        TranslatedSegment(id=0, en="Same line."),
        TranslatedSegment(id=1, en="Open Details panel."),
    ]
    trans_b = [
        TranslatedSegment(id=0, en="Same line."),
        TranslatedSegment(id=1, en="Open Property panel."),
    ]
    m_a = compute_metrics(segments, trans_a, UsageStats(requests=1))
    m_b = compute_metrics(segments, trans_b, UsageStats(requests=1))
    report = render_ab_report(
        clip_name="clip.mp4",
        profile_a="base",
        profile_b="glossary",
        segments=segments,
        trans_a=trans_a,
        trans_b=trans_b,
        metrics_a=m_a,
        metrics_b=m_b,
    )
    assert "Same line." not in report
    assert "Open Details panel." in report
    assert "Open Property panel." in report
