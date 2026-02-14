"""
LLM provider configuration (Step 1).

Initializes an LLM instance for the chosen provider and model.
The phoenix-evals LLM abstraction supports OpenAI, Anthropic, Google,
Vertex AI, Bedrock, LiteLLM, and LangChain out of the box.
"""

import logging
from typing import Any, Dict, Optional

from phoenix.evals import LLM

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = [
    "openai",
    "anthropic",
    "google",
    "vertexai",
    "bedrock",
    "litellm",
    "langchain",
]


def create_llm(
    *,
    provider: str,
    model: str,
    initial_per_second_request_rate: Optional[float] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> LLM:
    """Create and return a configured LLM instance.

    Args:
        provider: The LLM provider name (e.g. "openai", "anthropic").
        model: The model identifier (e.g. "gpt-4o", "claude-sonnet-4-20250514").
        initial_per_second_request_rate: Optional rate limit in requests/second.
            When set, the adaptive rate limiter starts at this rate.
        extra_kwargs: Additional keyword arguments forwarded to the underlying
            provider SDK client (e.g. api_key, base_url, temperature).

    Returns:
        A configured ``phoenix.evals.LLM`` instance.

    Raises:
        ValueError: If provider is not in the supported list.
    """
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider '{provider}'. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}"
        )

    kwargs: Dict[str, Any] = {}
    if initial_per_second_request_rate is not None:
        kwargs["initial_per_second_request_rate"] = initial_per_second_request_rate
    if extra_kwargs:
        kwargs.update(extra_kwargs)

    logger.info("Initializing LLM: provider=%s, model=%s", provider, model)
    llm = LLM(provider=provider, model=model, **kwargs)
    logger.info("LLM initialized successfully")
    return llm
