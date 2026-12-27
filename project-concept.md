# Project Concept: Technical Video Subtitle Generator (CJK → EN \& RU)

> Lean concept document for starting a new repository and running a fresh briefing session.
> Supersedes the earlier interactive Unreal Engine tutor concept after user discovery narrowed the real need to high-accuracy, domain-aware subtitle generation.

## 1\. Problem \& Goal

Build an open-source, Windows-friendly batch tool that generates accurate **English** and **Russian** subtitles for long-form technical video tutorials originally in **Chinese, Korean, or Japanese** (primarily Unreal Engine tutorials watched on platforms such as Bilibili).

### Why Existing Auto-Subtitles Fail

* Videos on Bilibili sometimes include auto-generated English subtitles and often have no usable subtitles at all.
* Generic auto-transcription and auto-translation routinely mangle or lose the meaning of **domain-specific technical terminology** — especially Unreal Engine editor UI labels, Blueprint node names, property/API names, and engine concepts (often compounded by CJK speakers code-switching into accented English technical terms).

### Success Criteria

* Produces clean, well-timed **English** and **Russian** subtitle files (`.srt` / `.vtt` / `.ass`) for **0.5–3 hour** tutorials without arbitrary duration caps.
* Preserves canonical Unreal Engine and technical terminology accurately in English, and renders natural Russian translations without distorting canonical UE UI/code terms.
* Runs reliably in unattended **overnight batches** with checkpoint/resume support.

## 2\. User, Usage Profile \& Scope

* **Audience:** Single primary user (personal pet project), developed **open-source**.
* **Source Languages:** Chinese (Mandarin), Korean, Japanese.
* **Target Subtitle Languages:** English and Russian.
* **Primary Domain:** Unreal Engine tutorials (extensible later to other technical domains via glossaries/prompts).
* **Video Length:** **0.5 to 3 hours** per video.
* **Batch Cadence \& Volume:**

  * **2–3 times per week**, **3–5 videos per batch**.
  * **≤ 20 hours of video per week** total.
* **Latency Requirement:** **Offline / overnight processing** is acceptable — real-time playback transcription is not required.

## 3\. Builder \& Engineering Goals

Beyond solving the learner's subtitle problem, this project serves two explicit developer goals:

1. **Systems Engineering \& Personal Software Factory:** Design a clean, modular, headless-testable architecture that can serve as a practical foundation for building and iterating on a small personal software factory (automated tests, deterministic fixtures, repeatable quality evals).
2. **AI Inference Experimentation (Local vs. Cloud API):**

   * Experiment with **local inference** on the target laptop (where overnight runs make local GPU processing practical).
   * Experiment with **cloud AI via API** (willing to spend money on API usage to compare quality, terminology accuracy, and cost against local models at ≤ 20 h/week).
   * Unused limits on an existing AI coding subscription are available for building the project.

## 4\. Hardware \& Runtime Environment

* **Target Machine:** Windows laptop with **RTX 5090 Laptop GPU (24 GB GDDR7)** and **64 GB RAM**.
* **GPU Availability:** Because processing runs **overnight / offline**, Unreal Editor is not competing for VRAM — the full 24 GB VRAM budget is available for local ASR and/or local LLM inference.
* **CUDA / Blackwell Note:** Verify RTX 5090 (`sm\_120`) compatibility for chosen local inference runtimes (`faster-whisper` / `ctranslate2`, `llama.cpp`, LM Studio, PyTorch, etc.) early.

## 5\. High-Level Pipeline Concept (Draft — To Be Finalized in Briefing)

```text
\[Video Batch (0.5–3h, ZH/KO/JA)]
        │
        ▼
1. Ingestion \& Audio Prep (ffmpeg; optional existing/soft sub extraction)
        │
        ▼
2. Speech-to-Text (CJK-accurate ASR with timestamps — e.g., local GPU)
        │
        ▼
3. Domain-Aware Translation \& Terminology Repair (EN + RU)
   - Context-windowed LLM translation (not isolated line-by-line MT)
   - UE terminology glossary \& Russian UE-term formatting rules
   - Pluggable OpenAI-compatible backend (local LLM vs. cloud API)
        │
        ▼
4. Subtitle Formatting \& Export (.srt / .ass — EN, RU, optional dual-sub)
```

*(Optional future/conditional stage — only if audio-only ASR + LLM fails on visual terms: selective frame/OCR sampling for on-screen UE UI labels or hardcoded Bilibili subtitles.)*

## 6\. Explicit Non-Goals (Dropped from Earlier Exploration)

To keep scope sharp for the new project, the following are **out of scope**:

* Forking or building a custom desktop video player (`LLPlayer` fork, WPF UI, docked chat panel). Users can play the generated subtitle files in any standard player (e.g., `mpv`, PotPlayer, VLC, or unmodified `LLPlayer`).
* Live Unreal Engine editor integration (`Unreal\_mcp`) or real-time concurrent GPU sharing with UE.
* Full-video CV/OCR is out of scope. Limited CV/OCR is only a late-stage possibility.

## 7\. Open Questions for the New Project Briefing Session

1. **Benchmark First (`M0` Eval Set):** Assemble 3–5 real 5-minute clips from ZH/KO/JA Bilibili UE tutorials (covering heavy UE jargon and code-switching) to objectively compare ASR + local LLM vs. cloud API translation quality before locking the pipeline.
2. **ASR Choice for CJK + English UE Code-Switching:** Compare `faster-whisper` (`large-v3` / `turbo`) vs. CJK-specialized ASR models (e.g., `SenseVoice`, `FunASR`, `Kotoba-Whisper`, `WhisperX`) on mixed CJK + English technical speech.
3. **Local vs. Cloud Translation Trade-off:** For ≤ 20 h/week overnight batches, does a local 24 GB VRAM model (e.g., Qwen / Gemma via `llama.cpp` / LM Studio) match cloud API models on ZH/KO/JA → EN/RU technical nuance, or is a hybrid (local ASR + cloud/local toggleable LLM) the sweet spot?
4. **Russian Terminology Convention:** Keep UE UI/node names in original English inside Russian subtitles (e.g., *"Откройте панель Details и добавьте узел Event Tick"*), provide parenthetical glosses, or make this a configurable style profile?
5. **Bilibili \& Visual Edge Cases:** Will inputs always be local video files, or should the tool optionally integrate `yt-dlp` / existing soft-sub extraction? Are hardcoded Chinese/Korean/Japanese burned-in subtitles common enough to warrant optional OCR fallback?
6. **Subtitle Delivery Format:** Separate `.en.srt` and `.ru.srt` files, bilingual stacked `.ass` / `.srt`, or both?
7. **Tech Stack \& Software-Factory Seams:** Pick one clean primary runtime (e.g., Python `uv` CLI/worker) with stage-level disk checkpoints, OpenAI-compatible provider abstraction, mocked unit/integration tests, and an automated eval harness for agent-driven development.

