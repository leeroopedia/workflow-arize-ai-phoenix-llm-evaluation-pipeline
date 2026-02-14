"""
Configuration loading and validation.

Reads YAML config files and merges them with CLI overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "llm": {
        "provider": "openai",
        "model": "gpt-4o",
        "initial_per_second_request_rate": None,
    },
    "evaluators": [
        {"name": "faithfulness", "type": "builtin"},
    ],
    "execution": {
        "async_mode": True,
        "concurrency": 3,
        "max_retries": 10,
        "exit_on_error": False,
    },
    "data": {
        "input_file": None,
        "column_mapping": None,
    },
    "output": {
        "output_dir": "results",
        "save_detailed": True,
        "print_summary": True,
    },
}


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load pipeline configuration from a YAML file.

    Missing keys are filled from ``DEFAULT_CONFIG``.

    Args:
        config_path: Path to a YAML configuration file.  If ``None``,
            the default configuration is returned.

    Returns:
        Merged configuration dictionary.
    """
    config = _deep_copy_dict(DEFAULT_CONFIG)

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        logger.info("Loading configuration from %s", path)
        with open(path) as f:
            user_config = yaml.safe_load(f) or {}

        config = _deep_merge(config, user_config)

    return config


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *override* into *base*, returning a new dict."""
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _deep_copy_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Simple deep copy for nested dicts and lists."""
    result: Dict[str, Any] = {}
    for key, value in d.items():
        if isinstance(value, dict):
            result[key] = _deep_copy_dict(value)
        elif isinstance(value, list):
            result[key] = list(value)
        else:
            result[key] = value
    return result
