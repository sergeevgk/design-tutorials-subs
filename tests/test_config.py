from __future__ import annotations

from pathlib import Path

import pytest

from subgen.config import load_config


def test_load_default_config_profiles() -> None:
    cfg = load_config()
    assert "dev-mock" in cfg.profiles
    assert "local-5090" in cfg.profiles
    assert "cloud-api" in cfg.profiles
    assert cfg.get_profile("dev-mock").domain_prompt is None
    assert cfg.get_profile("dev-mock").glossary_path is None


def test_load_custom_toml_config(tmp_path: Path) -> None:
    toml_path = tmp_path / "config.toml"
    toml_path.write_text(
        """
[defaults]
work_dir = "custom_work"
max_line_length = 40
chunk_size = 10

[profiles.ab-glossary]
asr_backend = "mock"
llm_backend = "mock"
domain_prompt = "Unreal Engine 5 tutorial."
glossary_path = "domains/unreal/glossary.toml"
""",
        encoding="utf-8",
    )
    cfg = load_config(toml_path)
    assert cfg.defaults.work_dir == Path("custom_work")
    assert cfg.defaults.max_line_length == 40
    assert cfg.defaults.chunk_size == 10
    prof = cfg.get_profile("ab-glossary")
    assert prof.domain_prompt == "Unreal Engine 5 tutorial."
    assert prof.glossary_path == "domains/unreal/glossary.toml"


def test_unknown_profile_raises() -> None:
    cfg = load_config()
    with pytest.raises(KeyError, match="missing"):
        cfg.get_profile("missing")
