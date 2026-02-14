#!/usr/bin/env python3
"""
Quick-start example: evaluate LLM outputs in under 20 lines.

Before running, set your API key:
    export OPENAI_API_KEY="sk-..."

Usage:
    python examples/quickstart.py
"""

import pandas as pd
from phoenix.evals import LLM
from phoenix.evals.evaluators import evaluate_dataframe
from phoenix.evals.metrics.faithfulness import FaithfulnessEvaluator

# 1. Configure the LLM judge
llm = LLM(provider="openai", model="gpt-4o")

# 2. Pick an evaluator
evaluator = FaithfulnessEvaluator(llm=llm)

# 3. Prepare data
df = pd.DataFrame([
    {
        "input": "What is the capital of France?",
        "output": "The capital of France is Paris.",
        "context": "France is a country in Western Europe. Its capital is Paris.",
    },
    {
        "input": "Who wrote Hamlet?",
        "output": "Hamlet was written by Charles Dickens.",
        "context": "Hamlet is a tragedy written by William Shakespeare.",
    },
])

# 4. Run the evaluation
results = evaluate_dataframe(dataframe=df, evaluators=[evaluator])

# 5. Inspect results
print(results[["input", "output", "faithfulness_score"]].to_string(index=False))
