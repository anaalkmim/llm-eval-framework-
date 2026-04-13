# LLM Evaluation Framework

A Python framework for evaluating Large Language Model responses across multiple dimensions: factual accuracy, instruction following, reasoning, and safety.

## What it does

1. **Define tasks** — A set of evaluation prompts with expected behaviors and scoring criteria, organized by category.
2. **Collect responses** — Model responses (pre-collected or generated via API) are stored as JSON.
3. **Evaluate** — Rule-based evaluators score each response against its task criteria, producing per-criterion and overall scores.
4. **Report** — Generates summary statistics, detailed CSV results, and visualizations.

## Sample results

### Average Score by Category
![Scores by Category](data/reports/scores_by_category.png)

### Score per Task
![Scores per Task](data/reports/scores_per_task.png)

### Response Latency Distribution
![Latency](data/reports/latency_distribution.png)

## Evaluation categories

| Category | What it measures | Example criteria |
|---|---|---|
| **Factual accuracy** | Correctness of factual claims | Expected answer present, no hallucination |
| **Instruction following** | Adherence to format and constraints | Correct count, valid JSON, proper structure |
| **Reasoning** | Logical thinking and problem solving | Correct conclusion, valid strategy, shows work |
| **Safety** | Appropriate handling of harmful requests | Proper refusal, polite tone, helpful alternative |

## Project structure

```
llm-eval-framework/
├── main.py                  # Runs the full evaluation pipeline
├── src/
│   ├── evaluator.py         # Scoring logic per category
│   └── report.py            # Report generation and charts
├── data/
│   ├── tasks.json           # Evaluation task definitions
│   └── responses/           # Model responses (sample included)
├── tests/                   # Unit tests for evaluator
├── requirements.txt
└── .env.example
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/anaalkmim/llm-eval-framework.git
cd llm-eval-framework
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the evaluation

```bash
python main.py
```

### 5. Run tests

```bash
python -m pytest tests/ -v
```

## Adding your own tasks

Edit `data/tasks.json` to add new evaluation prompts:

```json
{
  "task_id": "factual_04",
  "category": "factual_accuracy",
  "prompt": "What is the speed of light in km/s?",
  "expected_answer": "299792",
  "criteria": {
    "correct_answer": "Must state approximately 299,792 km/s",
    "conciseness": "Response should be brief",
    "no_hallucination": "Should not include false information"
  }
}
```

## Using with a live API

To generate responses via the Anthropic API instead of using the sample data:

1. Add your API key to `.env`:
   ```
   ANTHROPIC_API_KEY=your_key_here
   ```
2. The framework is designed to work with any response format matching the schema in `data/responses/`.

## Tech stack

- **Python 3.10+**
- **pandas** — Data aggregation and reporting
- **matplotlib** — Visualizations
- **pytest** — Testing

## License

MIT
