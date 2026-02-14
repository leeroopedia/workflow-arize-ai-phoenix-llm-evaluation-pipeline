"""
Built-in evaluator factory (Step 2a).

Provides access to Phoenix Evals' pre-built ClassificationEvaluators
for common quality metrics: faithfulness, correctness, document relevance,
hallucination (deprecated), and more.
"""

import logging
from typing import Any, Dict, List

from phoenix.evals import LLM
from phoenix.evals.evaluators import Evaluator
from phoenix.evals.metrics.correctness import CorrectnessEvaluator
from phoenix.evals.metrics.document_relevance import DocumentRelevanceEvaluator
from phoenix.evals.metrics.faithfulness import FaithfulnessEvaluator
from phoenix.evals.metrics.hallucination import HallucinationEvaluator

logger = logging.getLogger(__name__)

# Registry mapping evaluator names to their classes.
BUILTIN_EVALUATORS: Dict[str, type] = {
    "faithfulness": FaithfulnessEvaluator,
    "correctness": CorrectnessEvaluator,
    "document_relevance": DocumentRelevanceEvaluator,
    "hallucination": HallucinationEvaluator,  # deprecated; prefer faithfulness
}


def get_builtin_evaluator(
    *,
    name: str,
    llm: LLM,
    include_explanation: bool = True,
    **kwargs: Any,
) -> Evaluator:
    """Instantiate a built-in evaluator by name.

    Args:
        name: One of the keys in ``BUILTIN_EVALUATORS``.
        llm: The configured LLM instance to use for evaluation.
        include_explanation: Whether the LLM should provide reasoning
            alongside the classification label.
        **kwargs: Extra keyword arguments forwarded to the evaluator
            constructor (e.g. invocation parameters).

    Returns:
        A configured ``Evaluator`` instance.

    Raises:
        ValueError: If *name* is not a recognized built-in evaluator.
    """
    evaluator_cls = BUILTIN_EVALUATORS.get(name)
    if evaluator_cls is None:
        available = ", ".join(sorted(BUILTIN_EVALUATORS))
        raise ValueError(
            f"Unknown built-in evaluator '{name}'. Available: {available}"
        )

    if name == "hallucination":
        logger.warning(
            "HallucinationEvaluator is deprecated. Consider using 'faithfulness' instead."
        )

    logger.info("Creating built-in evaluator: %s", name)
    evaluator = evaluator_cls(llm=llm, include_explanation=include_explanation, **kwargs)
    return evaluator


def list_builtin_evaluators() -> List[str]:
    """Return sorted names of all available built-in evaluators."""
    return sorted(BUILTIN_EVALUATORS.keys())
