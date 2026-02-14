"""
Data loading and preparation (Step 3).

Loads evaluation data into a pandas DataFrame and applies
column mappings so that column names match evaluator input fields.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def load_data(
    file_path: str,
    column_mapping: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Load evaluation data from a CSV or JSON file.

    Args:
        file_path: Path to a ``.csv``, ``.json``, or ``.jsonl`` file.
        column_mapping: Optional mapping from source column names to
            evaluator input field names.  For example
            ``{"question": "input", "answer": "output"}``.

    Returns:
        A ``pd.DataFrame`` ready for evaluation.

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If *file_path* does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    ext = path.suffix.lower()
    logger.info("Loading data from %s", path)

    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext == ".json":
        df = pd.read_json(path)
    elif ext == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        raise ValueError(
            f"Unsupported file format '{ext}'. Use .csv, .json, or .jsonl"
        )

    logger.info("Loaded %d rows with columns: %s", len(df), list(df.columns))

    if column_mapping:
        df = apply_column_mapping(df, column_mapping)

    return df


def apply_column_mapping(
    df: pd.DataFrame,
    mapping: Dict[str, str],
) -> pd.DataFrame:
    """Rename DataFrame columns according to a mapping.

    Args:
        df: The input DataFrame.
        mapping: A dict of ``{source_column: target_column}`` renames.

    Returns:
        DataFrame with renamed columns.
    """
    rename_map = {}
    for source, target in mapping.items():
        if source in df.columns:
            rename_map[source] = target
        else:
            logger.warning(
                "Column mapping: source column '%s' not found in data", source
            )

    if rename_map:
        logger.info("Applying column mapping: %s", rename_map)
        df = df.rename(columns=rename_map)

    return df


def create_sample_data() -> pd.DataFrame:
    """Create a small sample DataFrame for demonstration purposes.

    Returns:
        A DataFrame with columns ``input``, ``output``, and ``context``
        suitable for faithfulness and correctness evaluation.
    """
    data: List[Dict[str, Any]] = [
        {
            "input": "What is the capital of France?",
            "output": "The capital of France is Paris.",
            "context": "France is a country in Western Europe. Its capital city is Paris.",
        },
        {
            "input": "Who wrote Romeo and Juliet?",
            "output": "Romeo and Juliet was written by Charles Dickens.",
            "context": "Romeo and Juliet is a tragedy written by William Shakespeare.",
        },
        {
            "input": "What is the boiling point of water?",
            "output": "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
            "context": (
                "At standard atmospheric pressure (1 atm), pure water boils "
                "at 100 degrees Celsius (212 degrees Fahrenheit)."
            ),
        },
        {
            "input": "What programming language is Phoenix written in?",
            "output": "Phoenix is written in Python with a React/TypeScript frontend.",
            "context": (
                "Phoenix is an open-source AI observability platform built "
                "with a Python/FastAPI backend and React/TypeScript frontend."
            ),
        },
        {
            "input": "How does photosynthesis work?",
            "output": (
                "Photosynthesis converts sunlight into chemical energy. "
                "Plants absorb carbon dioxide and release nitrogen."
            ),
            "context": (
                "Photosynthesis is the process by which plants convert "
                "light energy into chemical energy. Plants absorb carbon "
                "dioxide and water, using sunlight to produce glucose and oxygen."
            ),
        },
    ]
    return pd.DataFrame(data)
