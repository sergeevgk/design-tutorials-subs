from __future__ import annotations

from pathlib import Path

from subgen.cli import main
from subgen.config import AppConfig, DefaultsConfig, ProfileConfig
from subgen.pipeline import process_video, run_batch, work_dir_for


def test_pipeline_end_to_end_and_skip_if_exists(tmp_path: Path) -> None:
    video = tmp_path / "lesson1.mp4"
    video.write_bytes(b"fake")
    work_root = tmp_path / ".work"
    out_dir = tmp_path / "out"

    cfg = AppConfig(
        defaults=DefaultsConfig(work_dir=work_root),
        profiles={
            "dev-mock": ProfileConfig(name="dev-mock", asr_backend="mock", llm_backend="mock")
        },
    )
    prof = cfg.get_profile("dev-mock")

    res1 = process_video(video, cfg, prof, output_dir=out_dir)
    assert res1.ok
    assert res1.output_path is not None
    srt_path = Path(res1.output_path)
    assert srt_path.exists()
    content = srt_path.read_text(encoding="utf-8")
    assert "[EN]" in content

    # Second run skips already-translated chunks (0 LLM requests).
    res2 = process_video(video, cfg, prof, output_dir=out_dir)
    assert res2.ok
    assert res2.usage.requests == 0

    # Forced translate re-runs the translation stage.
    res3 = process_video(video, cfg, prof, output_dir=out_dir, force_stage="translate")
    assert res3.ok
    assert res3.usage.requests == 1
    assert (work_dir_for(video, work_root, prof.name) / "asr.segments.json").exists()


def test_run_batch_isolates_failures(tmp_path: Path) -> None:
    good = tmp_path / "a_good.mp4"
    good.write_bytes(b"ok")
    cfg = AppConfig(
        defaults=DefaultsConfig(work_dir=tmp_path / ".work"),
        profiles={
            "bad": ProfileConfig(name="bad", asr_backend="does-not-exist", llm_backend="mock")
        },
    )
    results = run_batch(tmp_path, cfg, cfg.get_profile("bad"))
    assert len(results) == 1
    assert not results[0].ok
    assert results[0].error is not None


def test_cli_eval_generates_report(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    report = tmp_path / "report.md"
    code = main(
        [
            "eval",
            str(video),
            "--profile-a",
            "dev-mock",
            "--profile-b",
            "dev-mock",
            "--out",
            str(report),
        ]
    )
    assert code == 0
    text = report.read_text(encoding="utf-8")
    assert "Metrics Summary" in text
    assert "No disagreements found" in text
