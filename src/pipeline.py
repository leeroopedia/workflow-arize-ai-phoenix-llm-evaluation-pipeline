"""
Core evaluation pipeline orchestrator.

Ties together Steps 1-5: LLM configuration, evaluator selection,
data preparation, execution, and result analysis.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

import pandas as pd
from phoenix.evals import LLM
from phoenix.evals.evaluators import Evaluator, async_evaluate_dataframe, evaluate_dataframe

from src.evaluators.builtin import get_builtin_evaluator
from src.evaluators.custom import create_classification_evaluator, create_code_evaluator
from src.llm.provider import create_llm
from src.utils.config import load_config
from src.utils.data import apply_column_mapping, load_data
from src.utils.results import print_summary, save_results, summarize_results

logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """Orchestrates the full LLM evaluation workflow.

    Args:
        config: Pipeline configuration dict (as returned by
            ``load_config``).  If ``None``, defaults are used.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or load_config()
        self.llm: Optional[LLM] = None
        self.evaluators: List[Evaluator] = []

    # ------------------------------------------------------------------
    # Step 1: Configure LLM Provider
    # ------------------------------------------------------------------

    def configure_llm(self) -> LLM:
        """Initialize the LLM provider from config.

        Returns:
            The configured ``LLM`` instance.
        """
        llm_config = self.config.get("llm", {})
        self.llm = create_llm(
            provider=llm_config.get("provider", "openai"),
            model=llm_config.get("model", "gpt-4o"),
            initial_per_second_request_rate=llm_config.get(
                "initial_per_second_request_rate"
            ),
        )
        return self.llm

    # ------------------------------------------------------------------
    # Step 2: Select or Create Evaluators
    # ------------------------------------------------------------------

    def setup_evaluators(self) -> List[Evaluator]:
        """Build the list of evaluators from config.

        Returns:
            List of configured ``Evaluator`` instances.
        """
        if self.llm is None:
            raise RuntimeError("Call configure_llm() before setup_evaluators()")

        eval_configs = self.config.get("evaluators", [])
        self.evaluators = []

        for entry in eval_configs:
            name = entry["name"]
            eval_type = entry.get("type", "builtin")

            if eval_type == "builtin":
                evaluator = get_builtin_evaluator(name=name, llm=self.llm)
            elif eval_type == "classification":
                evaluator = create_classification_evaluator(
                    name=name,
                    llm=self.llm,
                    prompt_template=entry["prompt_template"],
                    choices=entry["choices"],
                    include_explanation=entry.get("include_explanation", True),
                    direction=entry.get("direction", "maximize"),
                )
            else:
                raise ValueError(
                    f"Unknown evaluator type '{eval_type}' for '{name}'. "
                    "Use 'builtin' or 'classification'."
                )

            self.evaluators.append(evaluator)

        logger.info(
            "Configured %d evaluator(s): %s",
            len(self.evaluators),
            [e.name for e in self.evaluators],
        )
        return self.evaluators

    # ------------------------------------------------------------------
    # Step 3: Prepare Evaluation Data
    # ------------------------------------------------------------------

    def prepare_data(
        self,
        dataframe: Optional[pd.DataFrame] = None,
        input_file: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load or accept evaluation data and apply column mappings.

        Provide *either* a ready-made DataFrame or a path to a data file.

        Args:
            dataframe: A pre-loaded DataFrame.
            input_file: Path to a CSV/JSON/JSONL file.

        Returns:
            The prepared DataFrame.
        """
        data_config = self.config.get("data", {})
        column_mapping = data_config.get("column_mapping")

        if dataframe is not None:
            df = dataframe
        else:
            file_path = input_file or data_config.get("input_file")
            if file_path is None:
                raise ValueError(
                    "No data provided. Pass a DataFrame, an input_file argument, "
                    "or set data.input_file in config."
                )
            df = load_data(file_path)

        if column_mapping:
            df = apply_column_mapping(df, column_mapping)

        logger.info("Data prepared: %d rows, columns=%s", len(df), list(df.columns))
        return df

    # ------------------------------------------------------------------
    # Step 4: Execute Evaluation
    # ------------------------------------------------------------------

    def run(
        self,
        dataframe: pd.DataFrame,
        async_mode: Optional[bool] = None,
        concurrency: Optional[int] = None,
    ) -> pd.DataFrame:
        """Execute all evaluators against the data.

        Args:
            dataframe: The prepared evaluation data.
            async_mode: Use async execution.  Defaults to config value.
            concurrency: Number of concurrent LLM calls (async only).

        Returns:
            The results DataFrame augmented with score and execution
            detail columns.
        """
        if not self.evaluators:
            raise RuntimeError("Call setup_evaluators() before run()")

        exec_config = self.config.get("execution", {})
        use_async = async_mode if async_mode is not None else exec_config.get("async_mode", True)
        max_retries = exec_config.get("max_retries", 10)
        exit_on_error = exec_config.get("exit_on_error", False)
        conc = concurrency or exec_config.get("concurrency", 3)

        logger.info(
            "Running evaluation: async=%s, concurrency=%s, max_retries=%d",
            use_async,
            conc,
            max_retries,
        )

        if use_async:
            results_df = asyncio.run(
                async_evaluate_dataframe(
                    dataframe=dataframe,
                    evaluators=self.evaluators,
                    concurrency=conc,
                    max_retries=max_retries,
                    exit_on_error=exit_on_error,
                )
            )
        else:
            results_df = evaluate_dataframe(
                dataframe=dataframe,
                evaluators=self.evaluators,
                max_retries=max_retries,
                exit_on_error=exit_on_error,
            )

        logger.info("Evaluation complete")
        return results_df

    # ------------------------------------------------------------------
    # Step 5: Analyze and Store Results
    # ------------------------------------------------------------------

    def analyze(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        """Compute summary statistics and optionally save results.

        Args:
            results_df: The DataFrame returned by ``run()``.

        Returns:
            Summary statistics dict.
        """
        evaluator_names = [e.name for e in self.evaluators]
        summary = summarize_results(results_df, evaluator_names)

        output_config = self.config.get("output", {})
        if output_config.get("print_summary", True):
            print_summary(summary)

        if output_config.get("output_dir"):
            save_results(
                results_df,
                output_dir=output_config["output_dir"],
                summary=summary,
                save_detailed=output_config.get("save_detailed", True),
            )

        return summary

    # ------------------------------------------------------------------
    # Convenience: run the full pipeline
    # ------------------------------------------------------------------

    def execute(
        self,
        dataframe: Optional[pd.DataFrame] = None,
        input_file: Optional[str] = None,
    ) -> pd.DataFrame:
        """Run the complete pipeline from configuration to results.

        This is a convenience method that calls each step in order.

        Args:
            dataframe: Optional pre-loaded DataFrame.
            input_file: Optional path to a data file.

        Returns:
            The augmented results DataFrame.
        """
        self.configure_llm()
        self.setup_evaluators()
        df = self.prepare_data(dataframe=dataframe, input_file=input_file)
        results_df = self.run(df)
        self.analyze(results_df)
        return results_df
