# subgen

Batch CLI that generates English (`.en.srt`) subtitles from long-form (0.5–3 h) Chinese, Korean, or Japanese technical video tutorials (primarily Unreal Engine).

See [docs/design-v1.md](docs/design-v1.md) for the v1 design and scope.

## Fresh PC Setup (Windows)

### 1. Prerequisites

- **Git** (to clone the repo)
- **uv** (manages Python 3.12/3.13 and the virtual environment automatically):
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **ffmpeg** on `PATH`:
  ```powershell
  winget install Gyan.FFmpeg
  ```
  Restart your terminal after installing so `ffmpeg` is picked up on `PATH` (or set `ffmpeg_path` under `[defaults]` in `config.toml`).
- **NVIDIA GPU driver** (if using local CUDA ASR). You do **not** need to install the system CUDA Toolkit — `--extra asr-cuda` installs the required cuBLAS/cuDNN DLLs inside `.venv`.

### 2. Clone & Install Dependencies

```powershell
git clone https://github.com/sergeevgk/design-tutorials-subs.git
cd design-tutorials-subs
```

Pick the install command that matches your machine:

```powershell
# Recommended on Windows with an NVIDIA GPU (includes faster-whisper + cuBLAS/cuDNN)
uv sync --extra asr-cuda

# CPU-only or Linux/macOS ASR
uv sync --extra asr

# Development & mocked tests only (no GPU or ASR packages)
uv sync --dev
```

> You can also combine extras with dev tools, e.g. `uv sync --dev --extra asr-cuda`.

### 3. Configure Profiles

Copy the example config (`config.toml` is gitignored):

```powershell
Copy-Item config.example.toml config.toml
```

Choose or customize a profile in `config.toml`:

- **`dev-mock`** — no GPU, no API key; verifies the CLI and pipeline end-to-end.
- **`local-5090`** — `large-v3` (`float16`) + local OpenAI-compatible LLM server (LM Studio / Ollama / `llama.cpp`).
- **`cloud-api`** — `large-v3-turbo` + cloud OpenAI-compatible API (set your API key env var, e.g. `$env:OPENAI_API_KEY = "..."`).

Example for a **6 GB VRAM laptop GPU (e.g. RTX 3060)** using a local Ollama server (`qwen2.5:7b` or `qwen3:4b`/`8b`):

```toml
[profiles.laptop-3060-local]
asr_backend = "faster-whisper"
asr_model = "large-v3-turbo"
asr_device = "cuda"
asr_compute_type = "int8_float16"
vad_filter = true
llm_backend = "openai-compat"
llm_base_url = "http://127.0.0.1:11434/v1"
llm_model = "qwen2.5:7b"
llm_api_key_env = "SUBGEN_LOCAL_API_KEY"
llm_temperature = 0.2
llm_timeout_seconds = 180
llm_max_retries = 3
```

*(For **LM Studio**, set `llm_base_url = "http://127.0.0.1:1234/v1"` and your loaded model name. For **ASR-only** without any LLM, set `llm_backend = "mock"`.)*

Both `domain_prompt` and `glossary_path` are **optional and disabled by default** so you can A/B test whether they help or hurt.

### 4. Verify Setup

```powershell
# Quick check with no GPU/LLM required
uv run subgen check-setup --profile dev-mock

# Check ffmpeg, nvidia-smi, and your configured LLM endpoint
uv run subgen check-setup --profile local-5090
```

## Usage

```powershell
# Process a single video (writes <video>.en.srt next to it)
uv run subgen run path\to\video.mp4 --profile local-5090

# Batch a whole folder (failures are isolated so remaining videos continue)
uv run subgen run path\to\folder --profile local-5090

# Re-run a specific stage (audio | asr | translate | export)
uv run subgen run path\to\video.mp4 --profile local-5090 --force-stage translate

# Compare two profiles with a label-free disagreement-focused A/B report
uv run subgen eval path\to\clips --profile-a local-5090 --profile-b cloud-api --out report.md
```

Intermediate artifacts are cached in `.work/<profile>/<video>/` (`audio.wav`, `asr.segments.json`, `translate_en.chunks.jsonl`). Re-running the same command resumes from where it left off.

## Troubleshooting

- **`ffmpeg was not found on PATH`** — run `winget install Gyan.FFmpeg` and open a new terminal, or set `ffmpeg_path` under `[defaults]` in `config.toml`.
- **`Library cublas64_12.dll is not found`** — install with `uv sync --extra asr-cuda` (not just `--extra asr`).
- **LLM endpoint unreachable** — make sure Ollama (`ollama serve`), LM Studio server, or `llama.cpp` is running and matches `llm_base_url` in `config.toml`.
- **OOM on smaller GPUs** — use `asr_model = "large-v3-turbo"` or `"medium"` with `asr_compute_type = "int8_float16"`, and a 4-bit 4B–7B local LLM (or a `cloud-api` profile).

## Development

```powershell
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest
```

## License

[MIT](LICENSE)
