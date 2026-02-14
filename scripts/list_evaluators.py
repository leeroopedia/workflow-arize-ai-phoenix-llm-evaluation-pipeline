#!/usr/bin/env python3
"""
List available built-in evaluators and their expected input fields.

Usage:
    python scripts/list_evaluators.py
"""

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from src.evaluators.builtin import BUILTIN_EVALUATORS


def main() -> None:
    print("\nAvailable Built-in Evaluators")
    print("=" * 50)

    for name, cls in sorted(BUILTIN_EVALUATORS.items()):
        # Extract input schema fields if available
        schema_cls = None
        for attr_name in dir(cls):
            attr = getattr(cls, attr_name, None)
            if isinstance(attr, type) and hasattr(attr, "model_fields"):
                schema_cls = attr
                break

        print(f"\n  {name}")
        print(f"  {'─' * len(name)}")

        if hasattr(cls, "DIRECTION"):
            print(f"  Direction: {cls.DIRECTION}")

        if hasattr(cls, "CHOICES"):
            choices = cls.CHOICES
            if isinstance(choices, dict):
                labels = list(choices.keys())
            elif isinstance(choices, list):
                labels = choices
            else:
                labels = []
            print(f"  Labels:    {labels}")

        if schema_cls and hasattr(schema_cls, "model_fields"):
            fields = schema_cls.model_fields
            print(f"  Inputs:    {list(fields.keys())}")

    print()


if __name__ == "__main__":
    main()
