"""Tests for data loading and preparation utilities."""

import tempfile
from pathlib import Path

import pandas as pd

from src.utils.data import apply_column_mapping, create_sample_data


def test_create_sample_data() -> None:
    df = create_sample_data()
    assert len(df) == 5
    assert "input" in df.columns
    assert "output" in df.columns
    assert "context" in df.columns


def test_apply_column_mapping() -> None:
    df = pd.DataFrame({
        "question": ["What is AI?"],
        "answer": ["AI is artificial intelligence."],
    })
    mapped = apply_column_mapping(df, {"question": "input", "answer": "output"})
    assert "input" in mapped.columns
    assert "output" in mapped.columns
    assert "question" not in mapped.columns


def test_apply_column_mapping_missing_source() -> None:
    df = pd.DataFrame({"question": ["test"]})
    # Should not raise, just log a warning
    mapped = apply_column_mapping(df, {"nonexistent": "input"})
    assert "question" in mapped.columns


def test_load_csv_data() -> None:
    from src.utils.data import load_data

    df = create_sample_data()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.to_csv(f.name, index=False)
        loaded = load_data(f.name)

    assert len(loaded) == len(df)
    assert list(loaded.columns) == list(df.columns)
