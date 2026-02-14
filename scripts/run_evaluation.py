#!/usr/bin/env python3
"""
Run the LLM Evaluation Pipeline.

Evaluates LLM outputs using the Phoenix Evals framework with configurable
evaluators, providers, and data sources.

Usage:
    python scripts/run_evaluation.py --config config/default.yaml --input-file data.csv
    python scripts/run_evaluation.py --provider openai --model gpt-4o --evaluators faithfulness correctness
    python scripts/run_evaluation.py --demo  # Run with built-in sample data
    python scripts/run_evaluation.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path so that ``src`` is importable.
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from src.pipeline import EvaluationPipeline
from src.utils.config import load_config
from src.utils.data import create_sample_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML config file (default: built-in defaults)",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Path to a CSV, JSON, or JSONL data file",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="LLM provider (overrides config)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model name (overrides config)",
    )
    parser.add_argument(
        "--evaluators",
        nargs="+",
        default=None,
        help="Space-separated list of built-in evaluator names (overrides config)",
    )
    parser.add_argument(
        "--async-mode",
        action="store_true",
        default=None,
        help="Force async execution",
    )
    parser.add_argument(
        "--sync-mode",
        action="store_true",
        default=False,
        help="Force synchronous execution",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Number of concurrent LLM calls (async mode only)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save results (overrides config)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        default=False,
        help="Run with built-in sample data for demonstration",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load base config
    config = load_config(args.config)

    # Apply CLI overrides
    if args.provider:
        config["llm"]["provider"] = args.provider
    if args.model:
        config["llm"]["model"] = args.model
    if args.evaluators:
        config["evaluators"] = [
            {"name": name, "type": "builtin"} for name in args.evaluators
        ]
    if args.async_mode:
        config["execution"]["async_mode"] = True
    if args.sync_mode:
        config["execution"]["async_mode"] = False
    if args.concurrency:
        config["execution"]["concurrency"] = args.concurrency
    if args.output_dir:
        config["output"]["output_dir"] = args.output_dir
    if args.input_file:
        config["data"]["input_file"] = args.input_file

    # Create pipeline
    pipeline = EvaluationPipeline(config)

    logger.info("Starting LLM Evaluation Pipeline")
    logger.info(
        "Provider: %s | Model: %s",
        config["llm"]["provider"],
        config["llm"]["model"],
    )

    # Prepare data
    if args.demo:
        logger.info("Running in demo mode with sample data")
        dataframe = create_sample_data()
    else:
        dataframe = None

    # Execute full pipeline
    results_df = pipeline.execute(dataframe=dataframe, input_file=args.input_file)

    logger.info(
        "Pipeline finished. Results have %d rows and %d columns.",
        len(results_df),
        len(results_df.columns),
    )


if __name__ == "__main__":
    main()
