"""Tests for configuration loading and merging."""

import tempfile
from pathlib import Path

import yaml

from src.utils.config import DEFAULT_CONFIG, load_config


def test_load_default_config() -> None:
    config = load_config()
    assert config["llm"]["provider"] == "openai"
    assert config["llm"]["model"] == "gpt-4o"
    assert config["execution"]["async_mode"] is True


def test_load_config_from_file() -> None:
    custom = {
        "llm": {"provider": "anthropic", "model": "claude-sonnet-4-20250514"},
        "evaluators": [{"name": "correctness", "type": "builtin"}],
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(custom, f)
        f.flush()
        config = load_config(f.name)

    assert config["llm"]["provider"] == "anthropic"
    assert config["llm"]["model"] == "claude-sonnet-4-20250514"
    # Unset keys fall back to defaults
    assert config["execution"]["async_mode"] is True


def test_deep_merge_preserves_defaults() -> None:
    config = load_config()
    assert config["execution"]["concurrency"] == 3
    assert config["execution"]["max_retries"] == 10


def test_load_config_file_not_found() -> None:
    try:
        load_config("/nonexistent/path.yaml")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass
