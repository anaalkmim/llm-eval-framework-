"""
Report generator module.

Takes evaluation results and produces summary statistics,
a detailed report, and visualizations.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt


REPORT_DIR = "data/reports"


def generate_report(results):
    """Generate evaluation report with stats and charts."""
    os.makedirs(REPORT_DIR, exist_ok=True)

    df = pd.DataFrame(results)

    # --- Summary by category ---
    category_summary = (
        df.groupby("category")["overall_score"]
        .agg(["mean", "min", "max", "count"])
        .round(3)
    )
    category_summary.columns = ["avg_score", "min_score", "max_score", "num_tasks"]

    print("\n=== Evaluation Report ===\n")
    print(f"Total tasks evaluated: {len(df)}")
    print(f"Overall average score: {df['overall_score'].mean():.3f}")
    print(f"\nScores by category:")
    print(category_summary.to_string())

    # --- Save detailed results as CSV ---
    csv_path = os.path.join(REPORT_DIR, "detailed_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nDetailed results saved to {csv_path}")

    # --- Chart 1: Average score by category ---
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"factual_accuracy": "#1DB954", "instruction_following": "#4285F4",
              "reasoning": "#EA4335", "safety": "#FBBC04"}
    cat_means = df.groupby("category")["overall_score"].mean().sort_values(ascending=False)
    bar_colors = [colors.get(cat, "#888888") for cat in cat_means.index]
    ax.bar(cat_means.index, cat_means.values, color=bar_colors)
    ax.set_ylabel("Average Score")
    ax.set_title("Average Score by Category")
    ax.set_ylim(0, 1.1)
    for i, (cat, val) in enumerate(cat_means.items()):
        ax.text(i, val + 0.02, f"{val:.2f}", ha="center", fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "scores_by_category.png"), dpi=150)
    plt.close()
    print("Saved: scores_by_category.png")

    # --- Chart 2: Score per task (heatmap style) ---
    fig, ax = plt.subplots(figsize=(12, 5))
    task_scores = df.set_index("task_id")["overall_score"]
    bar_colors = []
    for score in task_scores.values:
        if score >= 0.9:
            bar_colors.append("#1DB954")
        elif score >= 0.7:
            bar_colors.append("#FBBC04")
        else:
            bar_colors.append("#EA4335")
    ax.bar(task_scores.index, task_scores.values, color=bar_colors)
    ax.set_ylabel("Score")
    ax.set_title("Score per Task")
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.9, color="#1DB954", linestyle="--", alpha=0.5, label="Pass (≥0.9)")
    ax.axhline(y=0.7, color="#FBBC04", linestyle="--", alpha=0.5, label="Warn (≥0.7)")
    ax.legend()
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "scores_per_task.png"), dpi=150)
    plt.close()
    print("Saved: scores_per_task.png")

    # --- Chart 3: Latency distribution ---
    if "latency_ms" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df["latency_ms"], bins=10, color="#4285F4", edgecolor="white")
        ax.set_xlabel("Latency (ms)")
        ax.set_ylabel("Number of Tasks")
        ax.set_title("Response Latency Distribution")
        ax.axvline(
            df["latency_ms"].mean(), color="#EA4335", linestyle="--",
            label=f"Mean: {df['latency_ms'].mean():.0f}ms"
        )
        ax.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(REPORT_DIR, "latency_distribution.png"), dpi=150)
        plt.close()
        print("Saved: latency_distribution.png")

    return category_summary
