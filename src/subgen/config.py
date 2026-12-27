"""TOML configuration and named profile loading."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DefaultsConfig:
    work_dir: Path = Path(".work")
    ffmpeg_path: str | None = None
    max_line_length: int = 42
    max_lines: int = 2
    context_before: int = 3
    context_after: int = 2
    chunk_size: int = 20


@dataclass(frozen=True)
class ProfileConfig:
    name: str
    asr_backend: str = "faster-whisper"
    asr_model: str = "large-v3"
    asr_device: str = "cuda"
    asr_compute_type: str = "float16"
    vad_filter: bool = True
    language: str | None = None
    llm_backend: str = "openai-compat"
    llm_base_url: str = "http://127.0.0.1:1234/v1"
    llm_model: str = "local-model"
    llm_api_key_env: str = "OPENAI_API_KEY"
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 120.0
    llm_max_retries: int = 3
    domain_prompt: str | None = None
    glossary_path: str | None = None


@dataclass(frozen=True)
class AppConfig:
    defaults: DefaultsConfig = field(default_factory=DefaultsConfig)
    profiles: dict[str, ProfileConfig] = field(default_factory=dict)

    def get_profile(self, name: str) -> ProfileConfig:
        if name not in self.profiles:
            available = ", ".join(sorted(self.profiles)) or "(none)"
            raise KeyError(f"Unknown profile {name!r}. Available: {available}")
        return self.profiles[name]


def _default_profiles() -> dict[str, ProfileConfig]:
    return {
        "dev-mock": ProfileConfig(
            name="dev-mock",
            asr_backend="mock",
            llm_backend="mock",
            language="zh",
        ),
        "local-5090": ProfileConfig(
            name="local-5090",
            asr_backend="faster-whisper",
            asr_model="large-v3",
            asr_device="cuda",
            asr_compute_type="float16",
            llm_backend="openai-compat",
            llm_base_url="http://127.0.0.1:1234/v1",
            llm_model="local-model",
            llm_api_key_env="SUBGEN_LOCAL_API_KEY",
        ),
        "cloud-api": ProfileConfig(
            name="cloud-api",
            asr_backend="faster-whisper",
            asr_model="large-v3-turbo",
            asr_device="cuda",
            asr_compute_type="float16",
            llm_backend="openai-compat",
            llm_base_url="https://api.openai.com/v1",
            llm_model="gpt-4o-mini",
            llm_api_key_env="OPENAI_API_KEY",
        ),
    }


def _opt_str(data: dict[str, Any], key: str, default: str | None = None) -> str | None:
    val = data.get(key, default)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"Config field {key!r} must be a string, got {type(val).__name__}")
    return val


def _parse_defaults(raw: dict[str, Any]) -> DefaultsConfig:
    return DefaultsConfig(
        work_dir=Path(str(raw.get("work_dir", ".work"))),
        ffmpeg_path=_opt_str(raw, "ffmpeg_path"),
        max_line_length=int(raw.get("max_line_length", 42)),
        max_lines=int(raw.get("max_lines", 2)),
        context_before=int(raw.get("context_before", 3)),
        context_after=int(raw.get("context_after", 2)),
        chunk_size=int(raw.get("chunk_size", 20)),
    )


def _parse_profile(name: str, raw: dict[str, Any]) -> ProfileConfig:
    return ProfileConfig(
        name=name,
        asr_backend=str(raw.get("asr_backend", "faster-whisper")),
        asr_model=str(raw.get("asr_model", "large-v3")),
        asr_device=str(raw.get("asr_device", "cuda")),
        asr_compute_type=str(raw.get("asr_compute_type", "float16")),
        vad_filter=bool(raw.get("vad_filter", True)),
        language=_opt_str(raw, "language"),
        llm_backend=str(raw.get("llm_backend", "openai-compat")),
        llm_base_url=str(raw.get("llm_base_url", "http://127.0.0.1:1234/v1")),
        llm_model=str(raw.get("llm_model", "local-model")),
        llm_api_key_env=str(raw.get("llm_api_key_env", "OPENAI_API_KEY")),
        llm_temperature=float(raw.get("llm_temperature", 0.2)),
        llm_timeout_seconds=float(raw.get("llm_timeout_seconds", 120.0)),
        llm_max_retries=int(raw.get("llm_max_retries", 3)),
        domain_prompt=_opt_str(raw, "domain_prompt"),
        glossary_path=_opt_str(raw, "glossary_path"),
    )


def load_config(path: Path | None = None) -> AppConfig:
    """Load TOML config from disk, or return built-in defaults if absent."""
    if path is None:
        default_path = Path("config.toml")
        if not default_path.exists():
            return AppConfig(profiles=_default_profiles())
        path = default_path
    elif not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("rb") as fh:
        raw = tomllib.load(fh)

    defaults = _parse_defaults(raw.get("defaults", {}))
    profiles = _default_profiles()
    for name, section in raw.get("profiles", {}).items():
        if not isinstance(section, dict):
            raise ValueError(f"Profile {name!r} must be a TOML table")
        profiles[str(name)] = _parse_profile(str(name), section)
    return AppConfig(defaults=defaults, profiles=profiles)
