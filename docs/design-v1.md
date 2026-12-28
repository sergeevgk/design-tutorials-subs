# v1 Design: Technical Video Subtitle Generator (CJK → EN)

> Distilled from the `/grill-me` design interview on [project-concept.md](../project-concept.md).
> Scope is intentionally narrowed to **English (`.en.srt`)** output and a clean, testable v1 architecture.

## 1. Scope & Non-Goals

**In scope (v1):**
- Open-source (**MIT**), Windows-friendly batch CLI generating **English (`.en.srt`)** subtitles for long-form (**0.5–3 h**) technical video tutorials in **Chinese, Korean, and Japanese** (primarily Unreal Engine).
- Local video/audio files or folders as input (unattended overnight batching with simple resume).
- Pluggable ASR and OpenAI-compatible LLM backends so local GPU and cloud API configs can be compared objectively.
- Label-free `eval` mode with reference-free metrics and disagreement-focused A/B diff reports.

**Postponed / out of scope (v1):**
- Russian translation (`.ru.srt`), bilingual stacked `.ass`, and Russian terminology conventions.
- `yt-dlp` / Bilibili URL downloading (local files/folders only in v1).
- OCR / frame sampling for hardcoded burned-in CJK subtitles (audio + LLM only in v1; revisit only if real failure cases justify it).
- Custom video player UI or live Unreal Engine editor integration.

## 2. Environment & Hardware Strategy

- **Runtime:** Python CLI managed with **`uv`**, pinned to **Python 3.12 or 3.13** for PyTorch/ASR wheel compatibility.
- **Dev & CI:** Must run cleanly without a 24 GB GPU using mocked backends, small models, or cloud APIs.
- **Target production machine:** Windows laptop with **RTX 5090 Laptop GPU (24 GB VRAM, `sm_120`)** and 64 GB RAM, running overnight via named TOML profiles.
- **System dependency:** `ffmpeg` resolved from `PATH`, with an optional `ffmpeg_path` override in config. If missing, fail fast with a clear install hint (e.g., `winget install Gyan.FFmpeg`).

## 3. CLI Surface

Three focused subcommands:
- `run <file_or_dir>` — process one video or batch a folder to `.en.srt`
- `eval <clip_or_dir>` — run and compare named config profiles, emitting a report
- `check-setup` — verify `ffmpeg`, CUDA/GPU availability, and configured LLM endpoint health

## 4. Configuration & Profiles

- **Format:** **TOML** (using stdlib `tomllib`), e.g., `config.toml` with named profiles (`dev-mock`, `local-5090`, `cloud-api`).
- **Optional domain prompt & glossary:** Both are **strictly toggleable** flags/config options (not forced on by default). This allows clean A/B testing of baseline generic LLM translation vs. domain prompt vs. glossary, avoiding assumptions about whether glossaries help or hurt (e.g., polysemy issues).

## 5. Pipeline Architecture

1. **Ingestion & Audio Prep (`ffmpeg`)**
   - Extract normalized audio for ASR.
   - If embedded soft/auto subtitle tracks exist (or a sidecar subtitle is provided), extract them as optional **reference/comparison artifacts** only — never fed into the LLM by default.
2. **ASR (`ASRProvider` protocol)**
   - First concrete adapter: **`faster-whisper` with Silero VAD** enabled to skip silences/music and reduce hallucinations.
   - Protocol seam stays ready for CJK-specialized models (`SenseVoice`, `FunASR`, `WhisperX`) during benchmarking.
3. **Translation (`CJK → EN`, single pass)**
   - Single **OpenAI-compatible** client (`base_url`, `api_key_env`, `model`, `temperature`, concurrency, retry/backoff) supporting both local servers (`llama.cpp`, LM Studio, Ollama) and cloud APIs.
   - **Immutable ASR segment IDs:** Send overlapping context windows of `[id] text` (read-only neighboring context + target lines to translate) and require strict ID-preserving JSON back.
   - Structured JSON output with graceful fenced-JSON fallback parser for local models, plus automatic retry/split on mismatched or missing IDs.
4. **Formatting & Export**
   - Deterministic post-processor converts translated segments into `.en.srt` (line wrapping, max 2 lines, CPS checks) with zero LLM involvement in timestamps.

## 6. Checkpointing & Overnight Batch Resilience

Keep checkpointing simple and human-inspectable:
- One plain **work directory per video** containing stage artifact files (`audio.wav`, `asr.segments.json`, `translate_en.chunks.jsonl`, optional extracted reference subs, and run telemetry).
- **Skip-if-exists** on rerun, with a `--force-stage` flag to invalidate and re-run a specific stage.
- **Batch failure policy:** Retry transient errors with backoff, preserve completed chunks, log the failure, continue processing remaining videos, print a final succeeded/failed summary, and exit non-zero if any video failed.

## 7. Label-Free Evaluation (`eval`)

Designed so zero CJK knowledge or manual term-list labeling is required:
1. **Reference-free automated checks:** CPS, line length, empty/dropped cues, repetition/hallucination flags, wall time, token counts, and estimated cost.
2. **Disagreement-focused A/B diff report (Markdown/HTML):** Run two configs on the same clip(s) and highlight **only the cues where they disagree** (with timestamps) so you can spot-check against the English Unreal Engine UI on screen.
3. **Optional reference comparison:** When a clip includes creator/auto English subtitles, include them alongside the output for reference.

## 8. Repository Hygiene & Software-Factory Baseline

- `pyproject.toml` + `uv` lockfile
- `Ruff` (lint & format)
- Strict type checking (`mypy` or `pyright`)
- `pytest` with deterministic mocked fixtures (no GPU or API key required)
- GitHub Actions CI workflow
- `LICENSE` (MIT)
