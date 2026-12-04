"""Binary metrics and paired patient bootstrap intervals for saved predictions."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve


def validated(y, score, decision=None):
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    if y.ndim != 1 or score.shape != y.shape or not len(y):
        raise ValueError("Expected nonempty aligned label and score vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError("Invalid binary labels or probability-range scores")
    decision = score >= .5 if decision is None else np.asarray(decision)
    if decision.shape != y.shape or not np.isin(decision, [0, 1]).all():
        raise ValueError("Invalid binary decisions")
    return y.astype(int), score, decision.astype(int)


def binary_metrics(y, score, decision=None):
    y, score, decision = validated(y, score, decision)
    tn = int(((y == 0) & (decision == 0)).sum())
    fp = int(((y == 0) & (decision == 1)).sum())
    fn = int(((y == 1) & (decision == 0)).sum())
    tp = int(((y == 1) & (decision == 1)).sum())
    ratio = lambda a, b: float(a / b) if b else None
    sensitivity, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    both = len(np.unique(y)) == 2
    return {
        "accuracy": float((y == decision).mean()),
        "auroc": float(roc_auc_score(y, score)) if both else None,
        # AP is the step-weighted area under the precision-recall curve, not trapezoidal PR area.
        "auprc_average_precision": float(average_precision_score(y, score)) if y.sum() else None,
        "sensitivity": sensitivity, "specificity": specificity,
        "ppv": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (sensitivity + specificity) / 2 if both else None,
        "brier_score": float(np.mean((score - y) ** 2)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def diagnostic_curves(y, score, bins=5):
    y, score, _ = validated(y, score)
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    calibration = []
    edges = np.linspace(0, 1, bins + 1)
    groups = np.minimum(np.searchsorted(edges, score, side="right") - 1, bins - 1)
    for i in range(bins):
        selected = groups == i
        calibration.append({"lower": float(edges[i]), "upper": float(edges[i + 1]),
                            "n": int(selected.sum()),
                            "mean_score": float(score[selected].mean()) if selected.any() else None,
                            "positive_fraction": float(y[selected].mean()) if selected.any() else None})
    roc = pr = None
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, score)
        roc = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    if y.sum():
        precision, recall, _ = precision_recall_curve(y, score)
        pr = {"precision": precision.tolist(), "recall": recall.tolist()}
    values, counts = np.unique(score, return_counts=True)
    return {"roc": roc, "pr": pr, "calibration": calibration,
            "score_values": values.tolist(), "score_counts": counts.tolist(),
            "fraction_exactly_half": float((score == .5).mean())}


def bootstrap_comparison(y, predictions, *, repetitions=2000, seed=6850, reference=None):
    """Resample the same patients for all methods; hold fitted models fixed.

    Ordinary patient bootstrap reflects sampling variation for this cohort.
    It does not account for model selection, repeated patients, or population
    prevalence under ICD enrichment. Undefined replicates are explicitly counted.
    """
    if type(repetitions) is not int or repetitions < 1 or not predictions:
        raise ValueError("Provide predictions and a positive bootstrap count")
    arrays = {name: validated(y, values[0], values[1]) for name, values in predictions.items()}
    if reference is not None and reference not in arrays:
        raise ValueError("Unknown paired comparison reference")
    observed = {name: binary_metrics(*values) for name, values in arrays.items()}
    keys = [key for key in next(iter(observed.values())) if key != "confusion_matrix"]
    samples = {name: {key: [] for key in keys} for name in arrays}
    differences = {name: {key: [] for key in keys} for name in arrays if name != reference}
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        index = rng.integers(0, len(y), len(y))
        measured = {name: binary_metrics(*(v[index] for v in values)) for name, values in arrays.items()}
        for name, metrics in measured.items():
            for key in keys:
                if metrics[key] is not None:
                    samples[name][key].append(metrics[key])
                if reference is not None and name != reference:
                    a, b = metrics[key], measured[reference][key]
                    if a is not None and b is not None:
                        differences[name][key].append(a - b)
    def interval(values):
        return {"lower": float(np.quantile(values, .025)) if values else None,
                "upper": float(np.quantile(values, .975)) if values else None,
                "valid_replicates": len(values), "undefined_replicates": repetitions - len(values)}
    return {"method": "paired ordinary patient percentile bootstrap; fixed fitted models",
            "seed": seed, "repetitions": repetitions, "confidence_level": .95,
            "metrics": observed,
            "intervals": {name: {key: interval(v) for key, v in metrics.items()} for name, metrics in samples.items()},
            "reference": reference,
            "paired_differences": {name: {key: interval(v) for key, v in metrics.items()}
                                   for name, metrics in differences.items()} if reference is not None else {}}
