
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


MODEL_NAMES = {
    "icd_baseline": "ICD Baseline",
    "single_llm": "Single LLM",
    "multi_agent": "Multi-Agent",
    "adaptive_agent": "Adaptive Agent"
}


def model_name(name):
    return MODEL_NAMES.get(name, name)


def save_plot(fig, output_dir, filename, synthetic=False):
    if synthetic:
        fig.suptitle("Synthetic infrastructure check", fontsize=11)
    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)


def plot_metrics(results, metrics, title, filename, output_dir, synthetic=False):

    names = list(results)
    x = np.arange(len(names))
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, metric in enumerate(metrics):

        values = [
            results[name]["metrics"].get(metric)
            for name in names
        ]

        positions = x + (i - (len(metrics) - 1) / 2) * width

        bars = ax.bar(
            positions,
            [v if v is not None else np.nan for v in values],
            width,
            label=metric.upper()
        )

        for bar, value in zip(bars, values):
            if value is not None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.015,
                    f"{value:.2f}",
                    ha="center",
                    fontsize=9
                )

    ax.set_xticks(x)
    ax.set_xticklabels([model_name(n) for n in names])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_plot(fig, output_dir, filename, synthetic)


def plot_confusion_matrices(results, output_dir, synthetic=False):

    for name, result in results.items():

        matrix = np.array(
            result["confusion_matrix"]["matrix"]
        )

        fig, ax = plt.subplots(figsize=(5, 5))

        image = ax.imshow(matrix, cmap="Blues")

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(matrix[i, j]),
                    ha="center",
                    va="center",
                    fontsize=16,
                    color=(
                        "white"
                        if matrix[i, j] > matrix.max() / 2
                        else "black"
                    )
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(model_name(name))

        fig.colorbar(image, ax=ax)

        save_plot(
            fig,
            output_dir,
            f"confusion_{name}.png",
            synthetic
        )


def plot_runtime(results, output_dir, synthetic=False):

    names = list(results)

    values = [
        results[name]["costs"]["latency_seconds_mean"]
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        [model_name(n) for n in names],
        values
    )

    if all(v > 0 for v in values):
        ax.set_yscale("log")

    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.3g}s",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center"
        )

    ax.set_ylabel("Mean prediction time (seconds)")
    ax.set_title("Model Runtime Comparison")
    ax.grid(axis="y", alpha=0.2)

    save_plot(fig, output_dir, "runtime.png", synthetic)


def plot_tokens(results, output_dir, synthetic=False):

    names = list(results)
    x = np.arange(len(names))

    inputs = [
        results[n]["costs"]["input_tokens"]
        for n in names
    ]

    outputs = [
        results[n]["costs"]["output_tokens"]
        for n in names
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        x - 0.18,
        [v if v is not None else np.nan for v in inputs],
        0.36,
        label="Input tokens"
    )

    ax.bar(
        x + 0.18,
        [v if v is not None else np.nan for v in outputs],
        0.36,
        label="Output tokens"
    )

    for i, (inp, out) in enumerate(zip(inputs, outputs)):
        if inp is None or out is None:
            ax.text(
                i, 0, "Unknown",
                ha="center", va="bottom"
            )

    ax.set_xticks(x)
    ax.set_xticklabels([model_name(n) for n in names])
    ax.set_ylabel("Total tokens")
    ax.set_title("LLM Token Usage")
    ax.legend()

    save_plot(fig, output_dir, "token_usage.png", synthetic)


def plot_llm_calls(results, output_dir, synthetic=False):

    names = list(results)

    values = [
        results[n]["costs"]["llm_calls"]
        / results[n]["n_patients"]
        for n in names
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        [model_name(n) for n in names],
        values
    )

    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_ylabel("Mean LLM calls per patient")
    ax.set_title("LLM Call Comparison")
    ax.set_ylim(0, max(values + [1]) * 1.2)

    save_plot(fig, output_dir, "llm_calls.png", synthetic)


def plot_adaptive_routes(results, output_dir, synthetic=False):

    adaptive = results.get("adaptive_agent")

    if adaptive is None:
        return

    routes = adaptive["routes"]

    if not routes or sum(routes.values()) == 0:
        return

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.pie(
        list(routes.values()),
        labels=list(routes.keys()),
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Adaptive Agent Routing")

    save_plot(fig, output_dir, "adaptive_routes.png", synthetic)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results",
        type=Path,
        default=Path(
            "data/processed/final_experiment_results.json"
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/figures")
    )

    args = parser.parse_args()

    with open(args.results) as f:
        report = json.load(f)

    results = report["results"]
    synthetic = report.get("data_version", "").startswith("fully-synthetic")

    if not results:
        raise ValueError("No model results found")

    args.output.mkdir(parents=True, exist_ok=True)

    plot_metrics(
        results,
        ["accuracy", "f1", "auroc"],
        "Overall Model Performance",
        "model_performance.png",
        args.output,
        synthetic
    )

    plot_metrics(
        results,
        ["sensitivity", "specificity", "ppv"],
        "Classification Performance",
        "classification_performance.png",
        args.output,
        synthetic
    )

    plot_confusion_matrices(results, args.output, synthetic)
    plot_runtime(results, args.output, synthetic)
    plot_tokens(results, args.output, synthetic)
    plot_llm_calls(results, args.output, synthetic)
    plot_adaptive_routes(results, args.output, synthetic)

    print("\nALL FIGURES GENERATED")
    print("Output directory:", args.output)


if __name__ == "__main__":
    main()
