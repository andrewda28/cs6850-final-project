"""Evaluate frozen cohorts in the approved environment and write aggregate JSON."""

import argparse
import csv
import json
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

from recover_icd_versions import resolve_diagnoses
from src.data_loader import HUMAN_LABEL_COLUMN, load_hw1
from src.evaluate_cohort import annotation_effort, load_independent
from src.evaluation import evaluate
from src.evidence import ENCOUNTER_COLUMNS, EvidenceSources, csv_rows, enrich_patients
from src.evidence_policy import POLICIES, prepare_evidence
from src.llm_client import LocalClient, LocalConfig
from src.models import AdaptiveAgent, ICDBaseline, MultiAgent, SingleLLM
from src.validation import require_same_patients

DEFAULT_COHORT_DIR = Path("data/processed")


def load_test_patients(diagnosis_file, base=DEFAULT_COHORT_DIR):
    patients, references, _ = load_independent(diagnosis_file, base)
    return patients, references


def _load_stratified(diagnosis_file, base):
    development_ids = set()
    for row in csv_rows(base / "stratified_development.csv", ("subject_id", HUMAN_LABEL_COLUMN)):
        subject = row["subject_id"].strip()
        if not subject or subject in development_ids:
            raise ValueError("Duplicate or missing development patient")
        if row[HUMAN_LABEL_COLUMN].strip() not in {"0", "1", "0.0", "1.0"}:
            raise ValueError("Invalid stratified development label")
        development_ids.add(subject)
    cohort = load_hw1([base / "stratified_test.csv"])
    if development_ids & cohort.development_ids:
        raise ValueError("Development and test overlap")
    if not development_ids or len(cohort.references) != len(cohort.encounters):
        raise ValueError("Expected nonempty development and test cohorts with binary test labels")
    patients, references = resolve_diagnoses(cohort, diagnosis_file)
    return patients, references, cohort.encounters


def load_stratified_patients(diagnosis_file, base=DEFAULT_COHORT_DIR):
    patients, references, _ = _load_stratified(diagnosis_file, base)
    return patients, references


def run(args):
    from build_icd_code_set import build_icd_code_set

    client = None
    sources = EvidenceSources()
    if not args.baseline_only:
        sources = EvidenceSources(**{name: getattr(args, name) for name in EvidenceSources.__dataclass_fields__})
        client = LocalClient(LocalConfig(
            model=args.local_model, approved=args.approved_local, base_url=args.local_url,
            timeout_seconds=args.timeout, context_tokens=args.context_tokens,
        ))
    if args.prediction_export and args.prediction_export.resolve() == args.output.resolve():
        raise ValueError("Aggregate and grading outputs must have distinct paths")
    for path in (() if args.context_preflight else (args.output, args.prediction_export)):
        if path is not None and (path.exists() or not path.parent.is_dir()):
            raise ValueError("Output paths must be new files in existing private directories")
    positive_codes = build_icd_code_set(args.excel, args.dictionary)
    models = [ICDBaseline(positive_codes, code_set_version="hw1-adrd-sd-ccw-provisional-v1")]
    load_cohort = _load_stratified if args.stratified else load_independent
    patients, references, admissions = load_cohort(args.diagnoses, args.cohort_dir)
    require_same_patients({p.patient_id for p in patients}, {r.patient_id for r in references})
    coverage = None
    context = None
    if client is not None:
        print("Loading evidence for selected admissions", flush=True)
        patients, coverage = enrich_patients(patients, admissions, sources)
        single = SingleLLM(client, threshold=args.threshold)
        multi = MultiAgent(client, threshold=args.threshold)
        models.extend([
            single,
            multi,
            AdaptiveAgent(client, lower=args.ambiguity_lower, upper=args.ambiguity_upper, threshold=args.threshold),
        ])
        patients, context = prepare_evidence(patients, client, single, multi, policy=args.evidence_policy)
        if args.context_preflight:
            print(json.dumps({"modality_coverage": coverage, "evidence_policy": context},
                             indent=2, sort_keys=True))
        if context["after"]["distinct_patients_over_budget"]:
            raise ExperimentError("Prompts still exceed the context budget. Use --context-preflight for aggregate sizes.")
        if args.context_preflight:
            return
        print(f"Context validated for {len(patients)} patients. "
              f"Evidence shortened for {context['patients_changed']} patients.", flush=True)
        client.check_ready()
    configs = {model.name: model.describe() for model in models}
    results = {}
    reference_review = None
    grading = {reference.patient_id: {"human_label": reference.label} for reference in references}
    for model in models:
        print(f"Evaluating {model.name} on {len(patients)} patients", flush=True)
        predictions = []
        for index, patient in enumerate(patients, 1):
            try:
                prediction = model.predict(patient)
            except (RuntimeError, ValueError):
                raise ExperimentError(f"{model.name} failed at case {index}/{len(patients)}") from None
            if prediction.patient_id != patient.patient_id or prediction.model_name != model.name:
                raise ValueError("Prediction identity mismatch")
            predictions.append(prediction)
            if args.prediction_export:
                grading[patient.patient_id][model.name] = prediction.predicted_label
            if index % 10 == 0:
                print(f"  {index}/{len(patients)} complete", flush=True)
        result = evaluate(references, predictions)
        reference_review = result.pop("reference_review")
        if model.name == "adaptive_agent":
            count = result["routes"].get("single_to_multi", 0)
            result["escalation"] = {"count": count, "fraction": count / len(predictions)}
        results[model.name] = result

    cohort_name = "stratified_test.csv" if args.stratified else "test_cohort.csv"
    selected_rows = list(csv_rows(args.cohort_dir / cohort_name, ENCOUNTER_COLUMNS))
    selected = len(selected_rows)
    report = {
        "schema_version": 1,
        "python_version": platform.python_version(),
        "data_version": "hw1-retrospective-stratified-v1" if args.stratified else "independent-test-cohort-v1",
        "sampling": "retrospective stratified HW1 split" if args.stratified else "supplied independently reviewed cohort; verify its sampling manifest",
        "selected_patients": selected,
        "evaluated_patients": len(references),
        "uncertain_exclusions": selected - len(references),
        "models": configs,
        "results": results,
        "reference_review": reference_review,
        "modality_coverage": coverage,
        "evidence_policy": context,
        "evidence_window": "selected admission only" if coverage is not None else None,
    }
    if args.stratified:
        report.update(
            development_patients=sum(1 for _ in csv_rows(args.cohort_dir / "stratified_development.csv", ("subject_id",))),
            pre_split_uncertain_exclusions=None,
            reference_source="Existing HW1 annotations",
            prior_data_exposure="Retrospective HW1 cohort; previously inspected model outcomes, not an untouched holdout",
        )
    else:
        report["cohort_annotation_effort"] = annotation_effort(args.cohort_dir)
    if args.prediction_export:
        def write_predictions(handle):
            writer = csv.DictWriter(handle, fieldnames=["case_number", "human_label", *configs])
            writer.writeheader()
            for number, (_, row) in enumerate(sorted(grading.items()), 1):
                writer.writerow({"case_number": number, **row})

        write_private(args.prediction_export, write_predictions)
    write_private(args.output, lambda handle: json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False))
    return report


def write_private(path, write):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent) as handle:
        write(handle)
        handle.flush()
        path.hardlink_to(handle.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stratified", action="store_true")
    for option in ("diagnoses", "dictionary", "excel"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--cohort-dir", type=Path, default=DEFAULT_COHORT_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prediction-export", type=Path, help="Optional restricted grading CSV")
    for name in EvidenceSources.__dataclass_fields__:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--local-model")
    parser.add_argument("--local-url", default="http://127.0.0.1:8000")
    parser.add_argument("--approved-local", action="store_true")
    parser.add_argument("--context-tokens", type=int)
    parser.add_argument("--context-preflight", action="store_true", help="Print aggregate context diagnostics without inference")
    parser.add_argument("--evidence-policy", choices=POLICIES, default="full",
                        help="Keep full evidence or apply a shared deterministic length bound")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--ambiguity-lower", type=float, default=0.35)
    parser.add_argument("--ambiguity-upper", type=float, default=0.65)
    args = parser.parse_args()
    if not args.baseline_only and not (args.local_model and args.approved_local and args.context_tokens):
        parser.error("Full evaluation requires --local-model, --approved-local and --context-tokens")
    if args.context_preflight and (args.baseline_only or args.output or args.prediction_export):
        parser.error("--context-preflight requires LLM configuration and writes only to stdout")
    if args.output is None and not args.context_preflight:
        prefix = "stratified_" if args.stratified else "test_" if args.baseline_only else "final_"
        suffix = "icd_baseline_results.json" if args.baseline_only else "experiment_results.json"
        args.output = args.cohort_dir / (prefix + suffix)
    try:
        run(args)
    except (OSError, ImportError, KeyError):
        parser.exit(1, "Experiment failed reading inputs, loading dependencies, or writing output.\n")
    except RuntimeError:
        parser.exit(1, "Experiment failed during local model verification.\n")
    except ValueError as exc:
        parser.exit(1, f"Experiment failed. {exc}\n" if type(exc) is ExperimentError else
                    "Experiment failed validation. Check cohort, source schemas, and local context settings.\n")
    if not args.context_preflight:
        print("Saved aggregate results")


class ExperimentError(ValueError):
    """A diagnostic suitable for terminal output."""


if __name__ == "__main__":
    main()
