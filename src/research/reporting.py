"""Export aggregate tables and static research figures from aligned predictions."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from src.research.metrics import diagnostic_curves


def figures(output, y, predictions, metrics):
    output = Path(output)
    plt.rcParams.update({"font.size": 10, "savefig.dpi": 300})
    color_count = 10 if len(predictions) <= 10 else 20
    colors = plt.get_cmap(f"tab{color_count}")
    for field, xlabel, ylabel, file_name in (
        ("roc", "False-positive rate", "Sensitivity", "roc"),
        ("pr", "Recall", "Precision", "precision_recall"),
        ("calibration", "Mean predicted score", "Observed positive fraction", "calibration"),
    ):
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        for index, (name, (score, _)) in enumerate(predictions.items()):
            curves = diagnostic_curves(y, score)
            values = curves[field]
            if field == "calibration":
                values = [b for b in values if b["n"]]
                ax.plot([b["mean_score"] for b in values], [b["positive_fraction"] for b in values],
                        marker="o", label=name, color=colors(index % color_count))
            elif values:
                x, v = (values["fpr"], values["tpr"]) if field == "roc" else (values["recall"], values["precision"])
                ax.plot(x, v, label=name, color=colors(index % color_count))
        if field in {"roc", "calibration"}:
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        else:
            ax.axhline(np.mean(y), linestyle="--", color="gray", linewidth=1, label="Cohort prevalence")
        # Leave space around perfect curves so they do not disappear under the axes.
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(-.02, 1.02), ylim=(-.02, 1.02),
               xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
        fig.savefig(output / f"{file_name}.png")
        fig.savefig(output / f"{file_name}.pdf")
        plt.close(fig)
    with PdfPages(output / "scores_and_confusion.pdf") as pdf:
        for index, (name, (score, _)) in enumerate(predictions.items(), 1):
            fig, (hist, cm) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
            for label, color in ((0, "#2166ac"), (1, "#b2182b")):
                hist.hist(np.asarray(score)[np.asarray(y) == label], bins=np.linspace(0, 1, 11),
                          alpha=.55, label=f"Human label {label}", color=color)
            hist.set(title=name, xlabel="Score", ylabel="Patients")
            hist.legend(fontsize=8)
            values = metrics[name]["confusion_matrix"]
            cm.imshow(values, cmap="Blues", vmin=0)
            for i in range(2):
                for j in range(2):
                    color = "white" if values[i][j] > np.max(values) / 2 else "black"
                    cm.text(j, i, str(values[i][j]), ha="center", va="center", color=color)
            cm.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Human label")
            pdf.savefig(fig)
            fig.savefig(output / f"model_{index:02d}_scores_confusion.png")
            plt.close(fig)
    fields = [k for k in next(iter(metrics.values())) if k != "confusion_matrix"]
    with (output / "comparison.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", *fields])
        writer.writeheader()
        for name, values in metrics.items():
            writer.writerow({"model": name, **{k: values[k] for k in fields}})


def tradeoff_figure(output, table):
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for row in table:
        ax.scatter(row["mean_calls"], row["balanced_accuracy"])
        ax.annotate(row["name"], (row["mean_calls"], row["balanced_accuracy"]), fontsize=7)
    ax.set(xlabel="Mean component LLM calls (replayed)", ylabel="Development inner-CV balanced accuracy",
           title="Selection diagnostics; not final performance estimates", ylim=(0, 1))
    fig.savefig(Path(output) / "development_cost_tradeoff.png")
    fig.savefig(Path(output) / "development_cost_tradeoff.pdf")
    plt.close(fig)
