"""Tests for result analysis utilities."""

import json

import pandas as pd

from src.utils.results import summarize_results


def test_summarize_with_numeric_scores() -> None:
    results_df = pd.DataFrame({
        "input": ["q1", "q2", "q3"],
        "output": ["a1", "a2", "a3"],
        "faithfulness_score": [
            json.dumps({"score": 1.0, "label": "faithful"}),
            json.dumps({"score": 0.0, "label": "unfaithful"}),
            json.dumps({"score": 1.0, "label": "faithful"}),
        ],
        "faithfulness_execution_details": [
            json.dumps({"status": "success"}),
            json.dumps({"status": "success"}),
            json.dumps({"status": "success"}),
        ],
    })

    summary = summarize_results(results_df, ["faithfulness"])

    assert summary["total_rows"] == 3
    faith = summary["evaluators"]["faithfulness"]
    assert faith["mean_score"] == round((1.0 + 0.0 + 1.0) / 3, 4)
    assert faith["success_count"] == 3
    assert faith["error_count"] == 0


def test_summarize_label_distribution() -> None:
    results_df = pd.DataFrame({
        "correctness_score": [
            json.dumps({"score": 1.0, "label": "correct"}),
            json.dumps({"score": 0.0, "label": "incorrect"}),
            json.dumps({"score": 1.0, "label": "correct"}),
        ],
    })

    summary = summarize_results(results_df, ["correctness"])
    dist = summary["evaluators"]["correctness"]["label_distribution"]
    assert dist["correct"] == 2
    assert dist["incorrect"] == 1
