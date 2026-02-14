"""
Result analysis and export (Step 5).

Provides helpers for summarizing evaluation results, computing
aggregate statistics, and saving outputs.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def summarize_results(
    results_df: pd.DataFrame,
    evaluator_names: List[str],
) -> Dict[str, Any]:
    """Compute aggregate statistics from an evaluation results DataFrame.

    Args:
        results_df: The DataFrame returned by ``evaluate_dataframe`` or
            ``async_evaluate_dataframe``.
        evaluator_names: Names of the evaluators that were run.

    Returns:
        A dict mapping each evaluator name to summary statistics.
    """
    summary: Dict[str, Any] = {
        "total_rows": len(results_df),
        "evaluators": {},
    }

    for name in evaluator_names:
        score_col = f"{name}_score"
        details_col = f"{name}_execution_details"
        eval_summary: Dict[str, Any] = {}

        if score_col in results_df.columns:
            scores = _extract_numeric_scores(results_df, score_col)
            if scores:
                eval_summary["mean_score"] = round(sum(scores) / len(scores), 4)
                eval_summary["min_score"] = min(scores)
                eval_summary["max_score"] = max(scores)
                eval_summary["scored_count"] = len(scores)

            labels = _extract_labels(results_df, score_col)
            if labels:
                label_counts: Dict[str, int] = {}
                for label in labels:
                    label_counts[label] = label_counts.get(label, 0) + 1
                eval_summary["label_distribution"] = label_counts

        if details_col in results_df.columns:
            statuses = _extract_statuses(results_df, details_col)
            success_count = sum(1 for s in statuses if s == "success")
            error_count = sum(1 for s in statuses if s != "success")
            eval_summary["success_count"] = success_count
            eval_summary["error_count"] = error_count

        summary["evaluators"][name] = eval_summary

    return summary


def print_summary(summary: Dict[str, Any]) -> None:
    """Print a human-readable summary to the console.

    Args:
        summary: The dict returned by ``summarize_results``.
    """
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total rows evaluated: {summary['total_rows']}")

    for name, stats in summary.get("evaluators", {}).items():
        print(f"\n--- {name} ---")
        if "mean_score" in stats:
            print(f"  Mean score:  {stats['mean_score']}")
            print(f"  Min score:   {stats['min_score']}")
            print(f"  Max score:   {stats['max_score']}")
        if "label_distribution" in stats:
            print("  Labels:")
            for label, count in stats["label_distribution"].items():
                print(f"    {label}: {count}")
        if "success_count" in stats:
            print(f"  Successes: {stats['success_count']}")
            print(f"  Errors:    {stats['error_count']}")

    print("=" * 60 + "\n")


def save_results(
    results_df: pd.DataFrame,
    output_dir: str,
    summary: Optional[Dict[str, Any]] = None,
    save_detailed: bool = True,
) -> Path:
    """Save evaluation results to disk.

    Args:
        results_df: The results DataFrame.
        output_dir: Directory to write output files.
        summary: Optional summary dict to save alongside the data.
        save_detailed: If True, save the full per-row results CSV.

    Returns:
        Path to the output directory.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if save_detailed:
        csv_path = out / "evaluation_results.csv"
        results_df.to_csv(csv_path, index=False)
        logger.info("Detailed results saved to %s", csv_path)

    if summary is not None:
        summary_path = out / "evaluation_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Summary saved to %s", summary_path)

    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_numeric_scores(
    df: pd.DataFrame, score_col: str
) -> List[float]:
    """Extract numeric score values from a score column."""
    scores: List[float] = []
    for val in df[score_col]:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        if isinstance(val, (int, float)):
            scores.append(float(val))
        elif isinstance(val, str):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, dict) and "score" in parsed:
                    s = parsed["score"]
                    if s is not None:
                        scores.append(float(s))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
    return scores


def _extract_labels(df: pd.DataFrame, score_col: str) -> List[str]:
    """Extract label strings from a score column."""
    labels: List[str] = []
    for val in df[score_col]:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, dict) and "label" in parsed:
                    label = parsed["label"]
                    if label is not None:
                        labels.append(str(label))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
    return labels


def _extract_statuses(
    df: pd.DataFrame, details_col: str
) -> List[str]:
    """Extract execution status strings from a details column."""
    statuses: List[str] = []
    for val in df[details_col]:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, dict) and "status" in parsed:
                    statuses.append(str(parsed["status"]))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass
        elif isinstance(val, dict) and "status" in val:
            statuses.append(str(val["status"]))
    return statuses
