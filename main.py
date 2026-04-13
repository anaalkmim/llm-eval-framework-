"""
LLM Evaluation Framework — Main runner.

Loads tasks and model responses, runs evaluations,
and generates a report with visualizations.

Usage:
    python main.py
"""

import json
from src.evaluator import evaluate_response
from src.report import generate_report

TASKS_PATH = "data/tasks.json"
RESPONSES_PATH = "data/responses/sample_responses.json"


def load_json(path):
    """Load a JSON file and return its contents."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_evaluation():
    """Run the full evaluation pipeline."""
    print("Loading tasks...")
    tasks = load_json(TASKS_PATH)
    tasks_by_id = {t["task_id"]: t for t in tasks}

    print("Loading model responses...")
    responses = load_json(RESPONSES_PATH)

    print(f"Evaluating {len(responses)} responses...\n")

    results = []
    for resp in responses:
        task_id = resp["task_id"]
        task = tasks_by_id.get(task_id)

        if task is None:
            print(f"  Warning: no task found for {task_id}, skipping.")
            continue

        scores = evaluate_response(task, resp["response"])

        results.append(
            {
                "task_id": task_id,
                "category": task["category"],
                "model": resp["model"],
                "overall_score": scores["overall"],
                "latency_ms": resp.get("latency_ms", 0),
                "criteria_scores": {
                    k: v for k, v in scores.items() if k != "overall"
                },
            }
        )

        status = "PASS" if scores["overall"] >= 0.9 else "WARN" if scores["overall"] >= 0.7 else "FAIL"
        print(f"  [{status}] {task_id}: {scores['overall']:.3f}")

    generate_report(results)
    print("\nEvaluation complete!")


if __name__ == "__main__":
    run_evaluation()
