"""Audit exports, select on development scores, and evaluate a frozen model.

All outputs are local research artifacts. Never commit actual patient score files.
"""

import argparse
import csv
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from src.research.artifacts import RunDirectory, read_scores
from src.research.audit import audit_exports, file_hash
from src.research.candidates import candidate_pool
from src.research.metrics import binary_metrics, bootstrap_comparison, diagnostic_curves
from src.research.selection import Candidate, FittedCandidate, nested_select


def metadata():
    root = Path(__file__).resolve().parent
    commit, dirty = None, None
    try:
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True)
        # An extracted source archive may sit inside an unrelated Git checkout.
        if top.returncode == 0 and Path(top.stdout.strip()).resolve() == root:
            revision = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                      capture_output=True, text=True)
            status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                    capture_output=True, text=True)
            commit = revision.stdout.strip() if revision.returncode == 0 else None
            dirty = bool(status.stdout) if status.returncode == 0 else None
    except FileNotFoundError:
        pass  # Git is optional for source archives; unknown provenance stays null.
    return {"commit": commit, "working_tree_dirty": dirty,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "packages": {name: version(name) for name in
                         ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "openpyxl")}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    configure = sub.add_parser("configure")
    configure.add_argument("--family", choices=("single", "multi", "adaptive", "all"), default="all")
    audit = sub.add_parser("audit")
    audit.add_argument("--hw1", nargs="+", required=True, type=Path)
    select = sub.add_parser("select")
    select.add_argument("--scores", required=True, type=Path)
    select.add_argument("--candidates", required=True, type=Path)
    select.add_argument("--cost-penalty", type=float, default=.02)
    select.add_argument("--seed", type=int, default=6850)
    select.add_argument("--outer-folds", type=int, default=5)
    select.add_argument("--inner-folds", type=int, default=3)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--scores", required=True, type=Path)
    evaluate.add_argument("--frozen", required=True, type=Path)
    evaluate.add_argument("--bootstrap", type=int, default=2000)
    evaluate.add_argument("--seed", type=int, default=6850)
    evaluate.add_argument("--reference", default="icd_baseline")
    for command in (configure, audit, select, evaluate):
        command.add_argument("--output", type=Path, required=True, help="New private run directory")
    args = parser.parse_args(argv)
    if args.command == "configure":
        store = RunDirectory(args.output)
        store.json("candidates.json", candidate_pool(args.family))
    elif args.command == "audit":
        report = audit_exports(args.hw1)
        store = RunDirectory(args.output)
        store.json("audit.json", report)
    elif args.command == "select":
        from src.research.reporting import tradeoff_figure
        data = read_scores(args.scores)
        definitions = json.loads(args.candidates.read_text())
        candidates = [Candidate(**{**c, "features": tuple(c["features"])}) for c in definitions]
        report = nested_select(data["patient_ids"], data["split"], data["labels"],
                               data["scores"], data["calls"], candidates,
                               seed=args.seed, outer_splits=args.outer_folds,
                               inner_splits=args.inner_folds, cost_penalty=args.cost_penalty)
        report["development_patient_ids"] = data["patient_ids"]
        report["development_score_sha256"] = file_hash(args.scores)
        report["candidate_sha256"] = file_hash(args.candidates)
        manifest_path = args.scores.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        report["inference_protocol_sha256"] = manifest.get("inference_protocol_sha256")
        report["development_exclusion_ids"] = manifest.get("cohort_patient_ids", data["patient_ids"])
        store = RunDirectory(args.output)
        store.json("frozen_selection.json", report)
        tradeoff_figure(store.path, report["final_selection_table"])
    else:
        from src.research.reporting import figures
        data = read_scores(args.scores)
        frozen = json.loads(args.frozen.read_text())
        if set(data["split"]) not in ({"test_exposed"}, {"test_untouched"}):
            raise ValueError("Final evaluation requires a single declared test split")
        if set(data["patient_ids"]) & set(frozen.get("development_exclusion_ids", frozen["development_patient_ids"])):
            raise ValueError("Development/test patient leakage")
        manifest_path = args.scores.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        fingerprint = frozen.get("inference_protocol_sha256")
        if fingerprint is not None and manifest.get("inference_protocol_sha256") != fingerprint:
            raise ValueError("Test inference protocol differs from frozen development protocol")
        if "selected_live" in data["scores"] and manifest.get("selection_sha256") != file_hash(args.frozen):
            raise ValueError("Live selected predictions were not generated with this frozen selection")
        model = FittedCandidate.restore(frozen["frozen_model"])
        x = np.column_stack([data["scores"][f] for f in model.candidate.features])
        selected = model.scores(x)
        predictions = {name: (score, data["decisions"][name]) for name, score in data["scores"].items()
                       if np.isfinite(score).all()}
        if "selected_candidate" in predictions:
            raise ValueError("Input model name conflicts with selected_candidate output")
        predictions["selected_candidate"] = selected, selected >= model.threshold
        predictions["always_positive"] = np.ones(len(x)), np.ones(len(x), dtype=int)
        predictions["always_negative"] = np.zeros(len(x)), np.zeros(len(x), dtype=int)
        report = bootstrap_comparison(data["labels"], predictions, repetitions=args.bootstrap,
                                      seed=args.seed, reference=args.reference)
        report["test_status"] = data["split"][0]
        report["n_patients"] = len(x)
        report["inference_protocol_verified"] = fingerprint is not None
        report["decision_source"] = data["decision_source"]
        report["measured_costs"] = data["costs"]
        report["selected_primary_result"] = "selected_live" if "selected_live" in predictions else "selected_candidate"
        report["frozen_sha256"] = file_hash(args.frozen)
        report["prediction_source_sha256"] = file_hash(args.scores)
        report["curves"] = {name: diagnostic_curves(data["labels"], score)
                            for name, (score, _) in predictions.items()}
        report["available_case_diagnostics"] = {
            name: {"n_available": int(np.isfinite(score).sum()), "n_missing": int(np.isnan(score).sum()),
                   "metrics": binary_metrics(data["labels"][np.isfinite(score)], score[np.isfinite(score)],
                                             data["decisions"][name][np.isfinite(score)])
                   if np.isfinite(score).any() else None,
                   "note": "Different availability subsets are not directly comparable"}
            for name, score in data["scores"].items() if np.isnan(score).any()}
        report["measured_component_calls"] = {name: int(values.sum()) for name, values in data["calls"].items()}
        costs = np.column_stack([data["calls"][f] for f in model.candidate.features])
        report["selected_candidate_replayed_calls"] = int(model.calls(x, costs).sum())
        report["selected_candidate_escalation_fraction"] = float(model.routes(x).mean()) if model.candidate.kind == "adaptive" else None
        report["limitations"] = [
            "No test-label tuning performed by this command; test exposure is declared by the operator.",
            "Raw LLM scores are not assumed calibrated; Brier/calibration are descriptive.",
            "Replayed routing costs do not establish live runtime savings.",
            "Bootstrap intervals condition on fitted models and do not correct prior cohort or prompt-selection bias.",
        ]
        store = RunDirectory(args.output)
        store.json("evaluation.json", report)
        with store.text_file("aligned_predictions.csv", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["patient_id", "human_label", "model", "score", "predicted_label"])
            for name, (score, decisions) in predictions.items():
                writer.writerows((pid, int(y), name, float(s), int(d)) for pid, y, s, d in
                                 zip(data["patient_ids"], data["labels"], score, decisions))
        figures(store.path, data["labels"], predictions, report["metrics"])
    store.json("environment.json", metadata())
    print(f"Saved {args.command} artifacts to the new run directory.")


if __name__ == "__main__":
    main()
