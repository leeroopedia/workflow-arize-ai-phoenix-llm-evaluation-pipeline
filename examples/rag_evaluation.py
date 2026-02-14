#!/usr/bin/env python3
"""
Example: evaluate a RAG pipeline for faithfulness and document relevance.

This script demonstrates a common use case — checking whether a
retrieval-augmented generation system returns faithful answers grounded
in the retrieved context.

Before running, set your API key:
    export OPENAI_API_KEY="sk-..."

Usage:
    python examples/rag_evaluation.py
"""

import pandas as pd
from phoenix.evals import LLM
from phoenix.evals.evaluators import evaluate_dataframe
from phoenix.evals.metrics.document_relevance import DocumentRelevanceEvaluator
from phoenix.evals.metrics.faithfulness import FaithfulnessEvaluator

# 1. Configure LLM
llm = LLM(provider="openai", model="gpt-4o")

# 2. Set up evaluators
faithfulness = FaithfulnessEvaluator(llm=llm)
relevance = DocumentRelevanceEvaluator(llm=llm)

# 3. Prepare RAG output data
df = pd.DataFrame([
    {
        "input": "What are the side effects of aspirin?",
        "output": (
            "Common side effects of aspirin include stomach upset, "
            "heartburn, and nausea. In rare cases it can cause "
            "allergic reactions or bleeding."
        ),
        "context": (
            "Aspirin (acetylsalicylic acid) may cause gastrointestinal "
            "side effects including stomach upset, heartburn, and nausea. "
            "Serious side effects include gastrointestinal bleeding, "
            "allergic reactions, and Reye's syndrome in children."
        ),
        "document_text": (
            "Aspirin is a nonsteroidal anti-inflammatory drug (NSAID). "
            "It is commonly used to reduce pain, fever, and inflammation. "
            "Side effects may include stomach upset and bleeding risk."
        ),
    },
    {
        "input": "How does solar energy work?",
        "output": (
            "Solar panels use nuclear fusion to generate electricity "
            "directly from uranium atoms in sunlight."
        ),
        "context": (
            "Solar energy works by converting sunlight into electricity "
            "using photovoltaic cells. These cells contain semiconductor "
            "materials that absorb photons and release electrons, "
            "creating an electric current."
        ),
        "document_text": (
            "Photovoltaic technology converts solar radiation into "
            "direct current electricity using semiconductors."
        ),
    },
])

# 4. Run faithfulness evaluation
print("Evaluating faithfulness...")
faith_results = evaluate_dataframe(dataframe=df, evaluators=[faithfulness])

# 5. Run relevance evaluation
print("Evaluating document relevance...")
rel_results = evaluate_dataframe(dataframe=df, evaluators=[relevance])

# 6. Display results
print("\n" + "=" * 60)
print("RAG Evaluation Results")
print("=" * 60)

for i, row in faith_results.iterrows():
    print(f"\nQuestion: {row['input']}")
    print(f"Faithfulness: {row.get('faithfulness_score', 'N/A')}")
    print(f"Relevance:    {rel_results.iloc[i].get('document_relevance_score', 'N/A')}")
