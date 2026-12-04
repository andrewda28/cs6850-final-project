"""Private, non-overwriting study artifacts and strict prediction-table loading."""

import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np


class RunDirectory:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False, mode=0o700)

    def json(self, name, value):
        if Path(name).name != name:
            raise ValueError("Artifact name must be a filename")
        fd = os.open(self.path / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")

    def text_file(self, name, *, newline=None):
        if Path(name).name != name:
            raise ValueError("Artifact name must be a filename")
        fd = os.open(self.path / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        return os.fdopen(fd, "w", newline=newline)


def read_scores(path):
    """Long-format predictions; every method must cover exactly the same patients.

    Required columns: patient_id, split, human_label, model, score, llm_calls.
    A blank score is permitted only for status=missing_evidence and zero calls.
    Such rows are unavailable modalities, never failed model responses.
    """
    status_path = Path(path).parent / "status.json"
    manifest_path = Path(path).parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if "evaluated_patients" in manifest and not status_path.exists():
        raise ValueError("Incomplete inference run has no completion marker")
    if status_path.exists() and json.loads(status_path.read_text()).get("status") != "complete":
        raise ValueError("Incomplete inference run cannot be used for selection or evaluation")
    required = {"patient_id", "split", "human_label", "model", "score", "llm_calls"}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        headers = reader.fieldnames or []
        if not required <= set(headers) or len(headers) != len(set(headers)):
            raise ValueError("Missing or duplicate prediction columns")
        rows = list(reader)
    records, identities, models = {}, {}, set()
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("Malformed prediction row")
        pid, model = row["patient_id"].strip(), row["model"].strip()
        if not pid or not model or (pid, model) in records:
            raise ValueError("Missing identity or duplicate patient/model prediction")
        split, label = row["split"].strip(), row["human_label"].strip()
        if split not in {"development", "test_exposed", "test_untouched"} or label not in {"0", "1"}:
            raise ValueError("Invalid split or binary human label")
        identity = (split, int(label))
        if pid in identities and identities[pid] != identity:
            raise ValueError("Patient occurs in conflicting splits or with conflicting labels")
        count = int(row["llm_calls"])
        if count < 0:
            raise ValueError("Negative LLM calls")
        if row["score"].strip():
            value = float(row["score"])
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid score")
        elif row.get("status") == "missing_evidence" and count == 0:
            value = np.nan
        else:
            raise ValueError("Missing prediction; parser failures cannot become neutral scores")
        if np.isfinite(value):
            raw_decision = row.get("predicted_label", str(int(value >= .5))).strip()
            if raw_decision not in {"0", "1"}:
                raise ValueError("Missing or invalid saved decision")
            decision = int(raw_decision)
        else:
            decision = np.nan
        costs = {}
        for name in ("latency_seconds", "input_tokens", "output_tokens", "human_review_seconds"):
            raw = row.get(name, "").strip()
            measured = float(raw) if raw else None
            if measured is not None and (not np.isfinite(measured) or measured < 0 or
                    (name.endswith("tokens") and measured != int(measured))):
                raise ValueError("Invalid measured cost")
            costs[name] = measured
        costs["route"] = row.get("route", "")
        identities[pid], records[(pid, model)] = identity, (value, count, decision, costs)
        models.add(model)
    ids = sorted(identities)
    if not ids or len(records) != len(ids) * len(models):
        raise ValueError("Missing model predictions or empty cohort")
    if "evaluated_patients" in manifest and len(ids) != manifest["evaluated_patients"]:
        raise ValueError("Patient count differs from the inference manifest")
    if "patient_ids" in manifest and set(ids) != set(manifest["patient_ids"]):
        raise ValueError("Patient identities differ from the inference manifest")
    if "prediction_models" in manifest and models != set(manifest["prediction_models"]):
        raise ValueError("Missing or unexpected models relative to the inference manifest")
    summaries = {}
    for model in sorted(models):
        summary = {"llm_calls": sum(records[(i, model)][1] for i in ids)}
        for name in ("latency_seconds", "input_tokens", "output_tokens", "human_review_seconds"):
            values = [records[(i, model)][3][name] for i in ids]
            unknown = sum(v is None for v in values)
            summary[name + "_total"] = None if unknown else sum(values)
            summary[name + "_unknown_patients"] = unknown
        total_latency = summary["latency_seconds_total"]
        summary["latency_seconds_per_patient"] = total_latency / len(ids) if total_latency is not None else None
        routes = [records[(i, model)][3]["route"] for i in ids]
        summary["routes"] = dict(Counter(routes))
        summary["escalation_fraction"] = (sum(r == "single_to_multi" for r in routes) / len(ids)
                                           if all(routes) and any(r in {"single_to_multi", "single_only"} for r in routes) else None)
        summaries[model] = summary
    return {"patient_ids": ids, "split": [identities[i][0] for i in ids],
            "labels": np.array([identities[i][1] for i in ids]),
            "scores": {m: np.array([records[(i, m)][0] for i in ids]) for m in sorted(models)},
            "calls": {m: np.array([records[(i, m)][1] for i in ids]) for m in sorted(models)},
            "decisions": {m: np.array([records[(i, m)][2] for i in ids]) for m in sorted(models)},
            "costs": summaries,
            "decision_source": "saved predicted_label" if "predicted_label" in headers else "derived using threshold 0.5"}
