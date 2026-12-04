"""Nested patient-level selection using development scores only.

LLM scores must come from frozen prompts that were not selected using these
validation folds. Folds evaluate the fitted aggregation/threshold/routing stages;
they do not remove bias from earlier prompt development on the same patients.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.research.metrics import binary_metrics


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str
    features: tuple[str, ...]
    regularization: float = 1.0
    band: tuple[float, float] | None = None
    fixed_threshold: float | None = None

    def __post_init__(self):
        if not self.name or self.kind not in {"identity", "mean", "max", "weighted", "logistic", "platt", "adaptive"}:
            raise ValueError("Invalid candidate name or kind")
        if not self.features or len(set(self.features)) != len(self.features):
            raise ValueError("Candidate features must be nonempty and unique")
        if self.kind in {"identity", "platt"} and len(self.features) != 1:
            raise ValueError("Single-score candidates require exactly one feature")
        if not np.isfinite(self.regularization) or self.regularization <= 0:
            raise ValueError("Regularization must be positive")
        if self.fixed_threshold is not None and not 0 <= self.fixed_threshold <= 1:
            raise ValueError("Threshold must be in [0,1]")
        if self.kind == "adaptive":
            if len(self.features) < 2 or self.band is None or len(self.band) != 2 or not 0 <= self.band[0] <= self.band[1] <= 1:
                raise ValueError("Adaptive routing requires an initial feature, specialists, and a valid band")
        elif self.band is not None:
            raise ValueError("Only adaptive candidates accept a routing band")


def best_threshold(y, scores):
    """Maximize balanced accuracy; resolve ties toward 0.5, then lower threshold."""
    if len(np.unique(y)) != 2:
        raise ValueError("Threshold fitting requires both classes")
    values = np.unique(scores)
    thresholds = np.unique(np.r_[0, .5, 1, (values[:-1] + values[1:]) / 2])
    decisions = np.asarray(scores)[:, None] >= thresholds
    quality = (decisions[np.asarray(y) == 1].mean(axis=0) +
               (~decisions[np.asarray(y) == 0]).mean(axis=0)) / 2
    best = max(range(len(thresholds)), key=lambda i: (quality[i], -abs(thresholds[i] - .5), -thresholds[i]))
    return float(thresholds[best])


def design(x):
    """Neutral value plus explicit missingness; fit coefficients only on training rows."""
    return np.column_stack([np.nan_to_num(x, nan=.5), np.isnan(x).astype(float)])


class FittedCandidate:
    def __init__(self, candidate):
        self.candidate = candidate
        self.weights = self.coefficients = self.intercept = None
        self.prior = None
        self.threshold = .5

    def fit(self, x, y):
        c = self.candidate
        self.prior = float(np.mean(y))
        if c.kind in {"logistic", "platt"}:
            model = LogisticRegression(C=c.regularization, solver="lbfgs", max_iter=2000)
            model.fit(design(x), y)
            self.coefficients = model.coef_[0]
            self.intercept = float(model.intercept_[0])
        elif c.kind == "weighted":
            # Nonnegative ridge least squares shrinks toward uniform weights.
            d = x.shape[1]
            matrix = np.vstack([np.nan_to_num(x, nan=.5), np.sqrt(c.regularization) * np.eye(d)])
            target = np.r_[y, np.full(d, np.sqrt(c.regularization) / d)]
            weights, _ = nnls(matrix, target)
            self.weights = weights / weights.sum() if weights.sum() else np.full(d, 1 / d)
        elif c.kind not in {"identity", "mean", "max", "adaptive"}:
            raise ValueError("Unsupported candidate kind")
        return self

    def scores(self, x):
        c = self.candidate
        if c.kind in {"logistic", "platt"}:
            z = np.clip(design(x) @ self.coefficients + self.intercept, -700, 700)
            return 1 / (1 + np.exp(-z))
        if c.kind == "identity":
            if np.isnan(x[:, 0]).any():
                raise ValueError("Integrated scores cannot be missing")
            return x[:, 0].copy()
        if c.kind == "adaptive":
            single, specialists = x[:, 0], x[:, 1:]
            if np.isnan(single).any() or c.band is None:
                raise ValueError("Adaptive routing needs initial scores and a frozen band")
            routed = self.routes(x)
            combined = self._available_mean(specialists, fallback=single)
            return np.where(routed, combined, single)
        if c.kind == "max":
            missing = np.isnan(x).all(axis=1)
            if missing.any() and self.prior is None:
                raise ValueError("No specialist evidence; provide an explicit fallback method")
            return np.where(missing, self.prior if self.prior is not None else 0,
                            np.where(np.isnan(x), -np.inf, x).max(axis=1))
        fallback = np.full(len(x), self.prior) if self.prior is not None else None
        return self._available_mean(x, weights=self.weights, fallback=fallback)

    @staticmethod
    def _available_mean(x, weights=None, fallback=None):
        weights = np.ones(x.shape[1]) if weights is None else weights
        denominator = (~np.isnan(x) * weights).sum(axis=1)
        if fallback is None and (denominator == 0).any():
            raise ValueError("No specialist evidence; provide an explicit fallback method")
        output = np.zeros(len(x)) if fallback is None else np.array(fallback, dtype=float, copy=True)
        np.divide((np.nan_to_num(x, nan=0) * weights).sum(axis=1), denominator,
                  out=output, where=denominator != 0)
        return output

    def routes(self, x):
        if self.candidate.kind != "adaptive":
            return np.zeros(len(x), dtype=bool)
        lower, upper = self.candidate.band
        return (x[:, 0] >= lower) & (x[:, 0] <= upper)

    def calls(self, x, component_calls):
        if self.candidate.kind == "adaptive":
            return component_calls[:, 0] + self.routes(x) * component_calls[:, 1:].sum(axis=1)
        return component_calls.sum(axis=1)

    def freeze(self):
        return {"candidate": asdict(self.candidate), "threshold": self.threshold,
                "weights": self.weights.tolist() if self.weights is not None else None,
                "coefficients": self.coefficients.tolist() if self.coefficients is not None else None,
                "intercept": self.intercept, "training_prevalence": self.prior,
                "missing_evidence_policy": "mean/max/weighted use the training-fold prevalence if no weighted evidence is available"}

    @classmethod
    def restore(cls, record):
        args = dict(record["candidate"])
        args["features"] = tuple(args["features"])
        if args["band"] is not None:
            args["band"] = tuple(args["band"])
        model = cls(Candidate(**args))
        model.threshold = record["threshold"]
        model.weights = None if record["weights"] is None else np.asarray(record["weights"])
        model.coefficients = None if record["coefficients"] is None else np.asarray(record["coefficients"])
        model.intercept = record["intercept"]
        model.prior = record.get("training_prevalence")
        if model.prior is not None and (not np.isfinite(model.prior) or not 0 <= model.prior <= 1):
            raise ValueError("Invalid frozen training prevalence")
        if not np.isfinite(model.threshold) or not 0 <= model.threshold <= 1:
            raise ValueError("Invalid frozen threshold")
        d = len(model.candidate.features)
        if model.candidate.kind == "weighted" and (model.weights is None or model.weights.shape != (d,) or
                not np.isfinite(model.weights).all() or (model.weights < 0).any() or not np.isclose(model.weights.sum(), 1)):
            raise ValueError("Invalid frozen weights")
        if model.candidate.kind in {"logistic", "platt"} and (model.coefficients is None or
                model.coefficients.shape != (2 * d,) or not np.isfinite(model.coefficients).all() or
                model.intercept is None or not np.isfinite(model.intercept)):
            raise ValueError("Invalid frozen logistic parameters")
        return model


def folds(y, requested, seed):
    if type(requested) is not int or requested < 2:
        raise ValueError("At least two folds are required")
    counts = np.bincount(y, minlength=2)
    n = min(requested, int(counts.min()))
    if n < 2:
        raise ValueError("Cross-validation needs at least two patients in each class")
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)


def fit_with_inner_cv(candidate, x, y, component_calls, *, splits=3, seed=6850, cost_penalty=.02):
    scores = np.empty(len(y))
    for train, valid in folds(y, splits, seed):
        fitted = FittedCandidate(candidate).fit(x[train], y[train])
        scores[valid] = fitted.scores(x[valid])
    threshold = candidate.fixed_threshold
    if threshold is None:
        threshold = best_threshold(y, scores)
    final = FittedCandidate(candidate).fit(x, y)
    final.threshold = threshold
    calls = final.calls(x, component_calls)
    quality = binary_metrics(y, scores, scores >= threshold)["balanced_accuracy"]
    # Selection objective is specified before inspecting development outcomes.
    objective = quality - cost_penalty * float(calls.mean())
    return final, {"objective": objective, "balanced_accuracy": quality,
                   "mean_calls": float(calls.mean()), "threshold": threshold}


def nested_select(patient_ids, split, y, scores, calls, candidates, *, seed=6850,
                  outer_splits=5, inner_splits=3, cost_penalty=.02):
    """Select a candidate inside each outer training fold, never on held-out labels."""
    ids = list(patient_ids)
    y = np.asarray(y)
    if len(set(ids)) != len(ids) or len(ids) != len(y) or not len(ids):
        raise ValueError("Expected unique patient-level records")
    if set(split) != {"development"} or len(split) != len(ids):
        raise ValueError("Selection accepts development patients only")
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("Selection requires both binary classes")
    y = y.astype(int)
    if not candidates or len({c.name for c in candidates}) != len(candidates):
        raise ValueError("Provide uniquely named candidates")
    if not np.isfinite(cost_penalty) or cost_penalty < 0:
        raise ValueError("Invalid call-cost penalty")
    matrices = {}
    for c in candidates:
        x = np.column_stack([scores[f] for f in c.features]).astype(float)
        costs = np.column_stack([calls[f] for f in c.features]).astype(float)
        if x.shape[0] != len(y) or costs.shape != x.shape:
            raise ValueError("Feature and cost alignment failure")
        if np.isinf(x).any() or ((x < 0) | (x > 1)).any():
            raise ValueError("Scores must be in [0,1] or explicitly missing")
        if not np.isfinite(costs).all() or (costs < 0).any() or (costs != np.floor(costs)).any():
            raise ValueError("Call counts must be measured nonnegative integers")
        matrices[c.name] = x, costs
    oof_scores, oof_decisions, oof_calls = (np.empty(len(y)) for _ in range(3))
    fold_report = []
    for number, (train, valid) in enumerate(folds(y, outer_splits, seed)):
        fitted = []
        for c in candidates:
            x, cost = matrices[c.name]
            model, report = fit_with_inner_cv(c, x[train], y[train], cost[train],
                                             splits=inner_splits, seed=seed + number + 1,
                                             cost_penalty=cost_penalty)
            fitted.append((report["objective"], -report["mean_calls"], c.name, model, report))
        _, _, name, model, report = max(fitted, key=lambda item: item[:3])
        x, cost = matrices[name]
        oof_scores[valid] = model.scores(x[valid])
        oof_decisions[valid] = oof_scores[valid] >= model.threshold
        oof_calls[valid] = model.calls(x[valid], cost[valid])
        fold_report.append({"fold": number, "n_train": len(train), "n_valid": len(valid),
                            "selected": name, "inner_selection": report})
    final_models = []
    selection_table = []
    for c in candidates:
        x, cost = matrices[c.name]
        model, report = fit_with_inner_cv(c, x, y, cost, splits=inner_splits,
                                         seed=seed, cost_penalty=cost_penalty)
        final_models.append((report["objective"], -report["mean_calls"], c.name, model))
        selection_table.append({"name": c.name, **report})
    winner = max(final_models, key=lambda item: item[:3])[3]
    return {"protocol": "nested stratified patient CV; development only",
            "objective": f"balanced_accuracy - {cost_penalty} * mean_LLM_calls",
            "seed": seed, "folds": fold_report, "final_selection_table": selection_table,
            "nested_oof_metrics": binary_metrics(y, oof_scores, oof_decisions),
            "nested_oof_mean_calls": float(oof_calls.mean()),
            "oof_scores": oof_scores.tolist(), "oof_decisions": oof_decisions.astype(int).tolist(),
            "frozen_model": winner.freeze(),
            "cost_note": "Replayed component calls; live runtime savings are not established",
            "limitation": "Does not remove bias from prior prompt development or prior data exposure"}
