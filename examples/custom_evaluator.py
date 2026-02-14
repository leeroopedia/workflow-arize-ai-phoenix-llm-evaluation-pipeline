#!/usr/bin/env python3
"""
Example: create a custom classification evaluator.

This script shows how to define domain-specific evaluation criteria
using a custom prompt template and label set.

Before running, set your API key:
    export OPENAI_API_KEY="sk-..."

Usage:
    python examples/custom_evaluator.py
"""

import pandas as pd
from phoenix.evals import LLM
from phoenix.evals.evaluators import ClassificationEvaluator, evaluate_dataframe

# 1. Configure the LLM judge
llm = LLM(provider="openai", model="gpt-4o")

# 2. Define a custom evaluator for professional tone
tone_evaluator = ClassificationEvaluator(
    name="tone",
    llm=llm,
    prompt_template=(
        "You are evaluating whether a customer support response is "
        "professional and empathetic in tone.\n\n"
        "Customer question: {{input}}\n"
        "Support response: {{output}}\n\n"
        "Is the response professional or unprofessional?"
    ),
    choices={"professional": 1.0, "unprofessional": 0.0},
    include_explanation=True,
    direction="maximize",
)

# 3. Prepare sample data
df = pd.DataFrame([
    {
        "input": "My order hasn't arrived yet.",
        "output": (
            "I'm sorry to hear about the delay. Let me look into "
            "your order status right away and provide an update."
        ),
    },
    {
        "input": "This product is terrible!",
        "output": "That's not our problem. Read the manual.",
    },
    {
        "input": "Can I get a refund?",
        "output": (
            "Of course! I'd be happy to help you with a refund. "
            "Could you share your order number so I can process it?"
        ),
    },
])

# 4. Run evaluation
results = evaluate_dataframe(dataframe=df, evaluators=[tone_evaluator])

# 5. Display results
print("\nTone Evaluation Results")
print("=" * 60)
for _, row in results.iterrows():
    print(f"\nQ: {row['input']}")
    print(f"A: {row['output'][:80]}...")
    print(f"Score: {row.get('tone_score', 'N/A')}")
