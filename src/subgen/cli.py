"""Command-line entrypoint for subgen (`run`, `eval`, `check-setup`)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from subgen.config import load_config
from subgen.eval import compute_metrics, render_ab_report
from subgen.ffmpeg import FFmpegNotFoundError, resolve_ffmpeg
from subgen.llm import OpenAICompatLLMClient, build_llm_client
from subgen.models import Segment
from subgen.pipeline import discover_inputs, process_video, run_batch, work_dir_for
from subgen.translate import load_chunk_checkpoint


def _load_segments_file(path: Path) -> list[Segment]:
    with path.open("r", encoding="utf-8") as fh:
        return [Segment.from_dict(item) for item in json.load(fh)]


def _cmd_check_setup(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    profile = config.get_profile(args.profile)
    ok = True

    try:
        ffmpeg_bin = resolve_ffmpeg(config.defaults.ffmpeg_path)
        print(f"[OK] ffmpeg: {ffmpeg_bin}")
    except FFmpegNotFoundError as exc:
        print(f"[FAIL] ffmpeg: {exc}")
        ok = False

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        print(f"[OK] nvidia-smi: {nvidia_smi}")
    else:
        print("[WARN] nvidia-smi not found on PATH (GPU checks unavailable)")

    if profile.llm_backend == "mock":
        print(f"[OK] LLM ({profile.name}): mock backend")
    else:
        client = build_llm_client(profile)
        if isinstance(client, OpenAICompatLLMClient):
            healthy, msg = client.health_check()
            status = "OK" if healthy else "FAIL"
            print(f"[{status}] LLM ({profile.name}): {msg}")
            if not healthy:
                ok = False

    return 0 if ok else 1


def _cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    profile = config.get_profile(args.profile)
    results = run_batch(
        args.input_path,
        config,
        profile,
        output_dir=args.output_dir,
        force_stage=args.force_stage,
    )
    succeeded = sum(1 for r in results if r.ok)
    failed = len(results) - succeeded

    for r in results:
        if r.ok:
            print(f"[OK] {r.video_path} -> {r.output_path}")
        else:
            print(f"[FAIL] {r.video_path}: {r.error}")

    print(f"Summary: {succeeded} succeeded, {failed} failed (total {len(results)})")
    return 0 if failed == 0 else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    profile_a = config.get_profile(args.profile_a)
    profile_b = config.get_profile(args.profile_b)
    clips = discover_inputs(args.input_path)
    if not clips:
        print(f"No media files found under {args.input_path}", file=sys.stderr)
        return 1

    reports: list[str] = []
    for clip in clips:
        res_a = process_video(clip, config, profile_a, force_stage=args.force_stage)
        res_b = process_video(clip, config, profile_b, force_stage=args.force_stage)

        work_a = work_dir_for(clip, config.defaults.work_dir, profile_a.name)
        work_b = work_dir_for(clip, config.defaults.work_dir, profile_b.name)
        segments_a = _load_segments_file(work_a / "asr.segments.json")
        trans_a_map = load_chunk_checkpoint(work_a / "translate_en.chunks.jsonl")
        trans_b_map = load_chunk_checkpoint(work_b / "translate_en.chunks.jsonl")
        trans_a = [trans_a_map[s.id] for s in segments_a if s.id in trans_a_map]
        trans_b = [trans_b_map[s.id] for s in segments_a if s.id in trans_b_map]

        metrics_a = compute_metrics(
            segments_a,
            trans_a,
            res_a.usage,
            max_line_length=config.defaults.max_line_length,
            max_lines=config.defaults.max_lines,
        )
        metrics_b = compute_metrics(
            segments_a,
            trans_b,
            res_b.usage,
            max_line_length=config.defaults.max_line_length,
            max_lines=config.defaults.max_lines,
        )
        reports.append(
            render_ab_report(
                clip_name=clip.name,
                profile_a=profile_a.name,
                profile_b=profile_b.name,
                segments=segments_a,
                trans_a=trans_a,
                trans_b=trans_b,
                metrics_a=metrics_a,
                metrics_b=metrics_b,
            )
        )

    combined = "\n---\n\n".join(reports)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(combined, encoding="utf-8")
        print(f"Wrote eval report to {args.out}")
    else:
        print(combined)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subgen",
        description="Generate English (.en.srt) subtitles from CJK technical video tutorials.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Process a video file or folder to .en.srt.")
    run_p.add_argument("input_path", type=Path, help="Video file or directory.")
    run_p.add_argument("--config", type=Path, default=None, help="Path to TOML config.")
    run_p.add_argument("--profile", default="dev-mock", help="Named profile from config.")
    run_p.add_argument("--output-dir", type=Path, default=None, help="Output directory.")
    run_p.add_argument(
        "--force-stage",
        choices=["audio", "asr", "translate", "export"],
        default=None,
        help="Invalidate and re-run a specific stage.",
    )
    run_p.set_defaults(func=_cmd_run)

    eval_p = sub.add_parser("eval", help="Compare two profiles with a label-free A/B report.")
    eval_p.add_argument("input_path", type=Path, help="Clip file or directory.")
    eval_p.add_argument("--config", type=Path, default=None, help="Path to TOML config.")
    eval_p.add_argument("--profile-a", required=True, help="First profile name.")
    eval_p.add_argument("--profile-b", required=True, help="Second profile name.")
    eval_p.add_argument("--out", type=Path, default=None, help="Write Markdown report to path.")
    eval_p.add_argument(
        "--force-stage",
        choices=["audio", "asr", "translate", "export"],
        default=None,
        help="Invalidate and re-run a specific stage.",
    )
    eval_p.set_defaults(func=_cmd_eval)

    check_p = sub.add_parser("check-setup", help="Check ffmpeg, GPU, and LLM endpoint health.")
    check_p.add_argument("--config", type=Path, default=None, help="Path to TOML config.")
    check_p.add_argument("--profile", default="dev-mock", help="Named profile to check.")
    check_p.set_defaults(func=_cmd_check_setup)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
