# Phoenix LLM Evaluation Pipeline

> Systematically evaluate LLM application outputs for quality metrics like faithfulness, correctness, and relevance using the Arize Phoenix Evals framework.

## Overview

### What is this?

This pipeline provides a structured workflow for assessing the quality of large language model (LLM) outputs. It uses an LLM-as-a-judge approach: a capable model (e.g., GPT-4o) evaluates the outputs of your application against criteria such as faithfulness to source context, factual correctness, and document relevance. Results are returned as scored, labeled DataFrames ready for analysis.

### Why use this?

Manually reviewing LLM outputs does not scale. Without automated evaluation, teams have no systematic way to detect hallucinations, measure answer quality across model changes, or run regression tests on prompt updates. This pipeline replaces ad-hoc spot-checking with repeatable, configurable evaluation runs that produce quantitative metrics.

### When to use this?

Use this pipeline when you need to:

- **Evaluate a RAG pipeline** — check whether generated answers are grounded in retrieved context
- **Benchmark models or prompts** — compare quality across different configurations using a consistent test set
- **Run regression tests** — verify that application changes have not degraded output quality
- **Score production data** — evaluate trace data exported from Phoenix to surface quality issues

**Example use cases:**
- Measuring hallucination rates in a customer support chatbot
- Comparing faithfulness scores between GPT-4o and Claude across a test dataset
- Running nightly correctness checks on a documentation Q&A system
- Evaluating document relevance in a search pipeline

---

## Quick Start

### Prerequisites

- Python 3.10+
- An API key for your chosen LLM provider (e.g., `OPENAI_API_KEY`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-arize-ai-phoenix-llm-evaluation-pipeline.git
cd workflow-arize-ai-phoenix-llm-evaluation-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your LLM provider API key
export OPENAI_API_KEY="sk-..."

# Run with built-in sample data (no data file needed)
python scripts/run_evaluation.py --demo

# Run with your own data
python scripts/run_evaluation.py --input-file data.csv --evaluators faithfulness correctness

# Run with a config file
python scripts/run_evaluation.py --config config/default.yaml --input-file data.csv
```

---

## Project Structure

```
workflow-arize-ai-phoenix-llm-evaluation-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml             # Default pipeline configuration
│   └── rag_evaluation.yaml      # RAG-specific evaluation config
├── src/
│   ├── __init__.py
│   ├── pipeline.py              # Main pipeline orchestrator (Steps 1-5)
│   ├── llm/
│   │   ├── __init__.py
│   │   └── provider.py          # Step 1: LLM provider setup
│   ├── evaluators/
│   │   ├── __init__.py
│   │   ├── builtin.py           # Step 2a: Built-in evaluator factory
│   │   └── custom.py            # Step 2b: Custom evaluator creation
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── templates.py         # Reference prompt templates
│   └── utils/
│       ├── __init__.py
│       ├── config.py            # YAML config loading and merging
│       ├── data.py              # Step 3: Data loading and preparation
│       └── results.py           # Step 5: Result analysis and export
├── scripts/
│   ├── run_evaluation.py        # Main CLI entry point
│   └── list_evaluators.py       # List available evaluators
├── examples/
│   ├── quickstart.py            # Minimal working example
│   ├── custom_evaluator.py      # Custom evaluator example
│   └── rag_evaluation.py        # RAG evaluation example
└── tests/
    ├── __init__.py
    ├── test_config.py           # Config loading tests
    ├── test_data.py             # Data utility tests
    └── test_results.py          # Result analysis tests
```

**Why this structure?** The pipeline follows a five-step workflow (configure LLM, select evaluators, prepare data, execute, analyze). The `src/` directory mirrors these steps: `llm/` handles provider setup, `evaluators/` handles selection and creation, `utils/data.py` handles preparation, `pipeline.py` orchestrates execution, and `utils/results.py` handles analysis. Configuration is separated into `config/` so different evaluation profiles (default, RAG-specific) can be maintained independently.

---

## Configuration

All settings can be specified via YAML config files, CLI flags, or both. CLI flags override config file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `llm.provider` | LLM provider name | `"openai"` |
| `llm.model` | Model identifier | `"gpt-4o"` |
| `evaluators[].name` | Evaluator name | `"faithfulness"` |
| `evaluators[].type` | `"builtin"` or `"classification"` | `"builtin"` |
| `execution.async_mode` | Use async execution | `true` |
| `execution.concurrency` | Max concurrent LLM calls | `3` |
| `execution.max_retries` | Retries per failed evaluation | `10` |
| `execution.exit_on_error` | Stop on first error | `false` |
| `data.input_file` | Path to input data file | `null` |
| `data.column_mapping` | Column name remapping | `null` |
| `output.output_dir` | Results output directory | `"results"` |
| `output.save_detailed` | Save per-row CSV | `true` |
| `output.print_summary` | Print stats to console | `true` |

### Available Built-in Evaluators

| Evaluator | Input Fields | Labels | Direction |
|-----------|-------------|--------|-----------|
| `faithfulness` | `input`, `output`, `context` | faithful / unfaithful | maximize |
| `correctness` | `input`, `output` | correct / incorrect | maximize |
| `document_relevance` | `input`, `document_text` | relevant / unrelated | maximize |
| `hallucination` | `input`, `output`, `context` | factual / hallucinated | minimize |

Run `python scripts/list_evaluators.py` to see the full list with details.

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows five steps, matching the Phoenix Evals workflow:

**Step 1 — Configure LLM Provider:** Instantiate an LLM judge. Authentication is read from environment variables (e.g., `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).

```python
from phoenix.evals import LLM
llm = LLM(provider="openai", model="gpt-4o")
```

**Step 2 — Select Evaluators:** Choose built-in metrics or define custom ones.

```python
from phoenix.evals.metrics.faithfulness import FaithfulnessEvaluator
evaluator = FaithfulnessEvaluator(llm=llm)
```

**Step 3 — Prepare Data:** Load your data into a pandas DataFrame with columns matching evaluator input fields.

```python
import pandas as pd
df = pd.read_csv("my_data.csv")  # must have 'input', 'output', 'context' columns
```

**Step 4 — Execute:** Run the evaluators against the DataFrame.

```python
from phoenix.evals.evaluators import evaluate_dataframe
results = evaluate_dataframe(dataframe=df, evaluators=[evaluator])
```

**Step 5 — Analyze:** Inspect scores, compute aggregates, and save results.

```python
print(results[["faithfulness_score"]].describe())
```

### Using the Pipeline Class

For convenience, `EvaluationPipeline` wraps all five steps:

```python
from src.pipeline import EvaluationPipeline
from src.utils.config import load_config

config = load_config("config/default.yaml")
pipeline = EvaluationPipeline(config)
results = pipeline.execute(input_file="data.csv")
```

### Custom Evaluators

Create domain-specific evaluators with custom prompt templates:

```python
from phoenix.evals.evaluators import ClassificationEvaluator

tone_eval = ClassificationEvaluator(
    name="tone",
    llm=llm,
    prompt_template="Is this response professional? Response: {{output}}",
    choices={"professional": 1.0, "unprofessional": 0.0},
)
```

Or use a simple Python function for deterministic checks:

```python
from phoenix.evals.evaluators import create_evaluator

@create_evaluator(name="length_check", kind="code")
def check_length(output: str) -> float:
    return 1.0 if len(output) < 500 else 0.0
```

### CLI Options

```
python scripts/run_evaluation.py --help

Options:
  --config PATH          YAML config file
  --input-file PATH      CSV, JSON, or JSONL data file
  --provider NAME        LLM provider (openai, anthropic, google, etc.)
  --model NAME           Model name (gpt-4o, claude-sonnet-4-20250514, etc.)
  --evaluators NAME ...  Built-in evaluator names
  --async-mode           Force async execution
  --sync-mode            Force synchronous execution
  --concurrency N        Concurrent LLM calls (async only)
  --output-dir PATH      Results output directory
  --demo                 Run with sample data
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions: type hints on all function signatures, docstrings with Args/Returns sections, and logging at INFO level for progress tracking.

---

## References

- [Arize Phoenix](https://github.com/Arize-ai/phoenix) — Open-source AI observability platform
- [Phoenix Evals Documentation](https://docs.arize.com/phoenix/evaluation/llm-evals) — Official evaluation framework docs
- [arize-phoenix-evals on PyPI](https://pypi.org/project/arize-phoenix-evals/) — The evaluation package used by this pipeline

---

## License

This project is provided under the [MIT License](https://opensource.org/licenses/MIT).
