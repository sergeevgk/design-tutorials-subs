# subgen

Batch CLI that generates English (`.en.srt`) subtitles from long-form (0.5–3 h) Chinese, Korean, or Japanese technical video tutorials (primarily Unreal Engine).

See [docs/design-v1.md](docs/design-v1.md) for the v1 design and scope.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- `ffmpeg` on `PATH` (Windows: `winget install Gyan.FFmpeg`) or set `ffmpeg_path` in `config.toml`
- Optional ASR extra for real local transcription: `uv sync --extra asr`

## Quick Start

```powershell
# Install dev environment (no GPU or API key required)
uv sync --dev

# Verify ffmpeg, GPU, and LLM endpoint health
uv run subgen check-setup --profile dev-mock

# Run on a single video or folder (writes <video>.en.srt)
uv run subgen run path\to\video.mp4 --profile dev-mock

# Compare two profiles with a label-free A/B diff report
uv run subgen eval path\to\clips --profile-a dev-mock --profile-b cloud-api --out report.md
```

Copy `config.example.toml` to `config.toml` to configure `local-5090` or `cloud-api` profiles. Both `domain_prompt` and `glossary_path` are optional and disabled by default so you can A/B test whether they help or hurt.

## Development

```powershell
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest
```

## License

[MIT](LICENSE)
