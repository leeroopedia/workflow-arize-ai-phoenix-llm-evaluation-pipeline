"""
Custom evaluator creation (Step 2b).

Demonstrates how to build custom evaluators using Phoenix Evals'
``ClassificationEvaluator`` and ``create_evaluator`` decorator.
"""

import logging
from typing import Any, Dict, List, Optional, Union

from phoenix.evals import LLM
from phoenix.evals.evaluators import ClassificationEvaluator, Evaluator, create_evaluator

logger = logging.getLogger(__name__)


def create_classification_evaluator(
    *,
    name: str,
    llm: LLM,
    prompt_template: str,
    choices: Union[List[str], Dict[str, Union[float, int]]],
    include_explanation: bool = True,
    direction: str = "maximize",
) -> ClassificationEvaluator:
    """Create a custom classification evaluator with an LLM judge.

    A ClassificationEvaluator sends a rendered prompt to the LLM and
    maps the response to one of the provided labels, optionally with
    numeric scores.

    Args:
        name: Evaluator display name.
        llm: The LLM instance to use as judge.
        prompt_template: A prompt string with ``{{variable}}`` placeholders
            (Mustache syntax) that will be filled from DataFrame columns.
        choices: Either a list of label strings or a dict mapping labels
            to numeric scores.
        include_explanation: Request an explanation alongside the label.
        direction: Optimization direction — "maximize" or "minimize".

    Returns:
        A configured ``ClassificationEvaluator``.

    Example::

        evaluator = create_classification_evaluator(
            name="tone",
            llm=llm,
            prompt_template=(
                "Is the following response professional in tone?\\n\\n"
                "Response: {{output}}\\n\\n"
                "Answer 'professional' or 'unprofessional'."
            ),
            choices={"professional": 1.0, "unprofessional": 0.0},
        )
    """
    logger.info("Creating custom classification evaluator: %s", name)
    evaluator = ClassificationEvaluator(
        name=name,
        llm=llm,
        prompt_template=prompt_template,
        choices=choices,
        include_explanation=include_explanation,
        direction=direction,
    )
    return evaluator


def create_code_evaluator(
    name: str,
    func: Any,
    direction: str = "maximize",
) -> Evaluator:
    """Wrap a plain Python function as a code-based evaluator.

    Use this for deterministic checks that do not need an LLM —
    for example, checking string length, regex patterns, or
    JSON validity.

    Args:
        name: Evaluator display name.
        func: A callable that accepts keyword arguments matching
            DataFrame column names and returns a score (float),
            label (str), bool, or a dict with "score"/"label"/"explanation".
        direction: Optimization direction.

    Returns:
        An ``Evaluator`` wrapping *func*.

    Example::

        def check_length(output: str) -> float:
            return 1.0 if len(output) < 500 else 0.0

        evaluator = create_code_evaluator("length_check", check_length)
    """
    logger.info("Creating code-based evaluator: %s", name)
    evaluator = create_evaluator(name=name, kind="code", direction=direction)(func)
    return evaluator
