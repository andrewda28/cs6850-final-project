
import argparse
import json
from pathlib import Path

import pandas as pd

from build_icd_code_set import build_icd_code_set
from recover_icd_versions import recover_icd_versions

from src.data_loader import HUMAN_LABEL_COLUMN
from src.schemas import ReferenceLabel, nonnegative
from src.patient_evidence import attach_patient_evidence
from src.evaluation import evaluate
from src.llm_client import LocalConfig, create_client

from src.models import (
    ICDBaseline,
    SingleLLM,
    MultiAgent,
    AdaptiveAgent
)


def review_effort(labels):
    """Shared annotation effort includes uncertain cases, not only evaluated ones."""
    durations = []
    for value in labels["review_seconds"]:
        if not value.strip():
            durations.append(None)
            continue
        try:
            seconds = float(value)
            nonnegative(seconds, "review_seconds")
        except (TypeError, ValueError):
            raise ValueError("Review effort must be finite, nonnegative seconds or blank") from None
        durations.append(seconds)
    unknown = sum(value is None for value in durations)
    return {"seconds_total": None if unknown else sum(durations),
            "patients_with_unknown_effort": unknown, "n_reviewed_patients": len(labels)}


def load_test_patients(diagnosis_file, *, base=Path("data/processed")):

    cohort = pd.read_csv(
        base / "test_cohort.csv",
        dtype=str,
        keep_default_na=False
    )

    labels = pd.read_csv(
        base / "test_reference_labels.csv",
        dtype=str,
        keep_default_na=False
    )

    exclusions = pd.read_csv(
        base / "development_exclusions.csv",
        dtype=str, keep_default_na=False
    )

    for frame in (cohort, labels):
        for column in ("subject_id", "hadm_id"):
            frame[column] = frame[column].str.strip()
            if frame[column].eq("").any():
                raise ValueError("Missing patient or admission identifier")
        if frame["subject_id"].duplicated().any():
            raise ValueError("Duplicate test patient or reference label")
    exclusions["subject_id"] = exclusions["subject_id"].str.strip()
    if exclusions["subject_id"].eq("").any():
        raise ValueError("Missing development exclusion identifier")

    if cohort.empty or labels.empty or len(cohort) != len(labels):
        raise ValueError("Expected matching nonempty cohort and reviewed labels")

    if cohort["subject_id"].duplicated().any():
        raise ValueError("Duplicate test patients")

    if set(cohort["subject_id"]) & set(exclusions["subject_id"]):
        raise ValueError("Development data leakage")

    keys = ["subject_id", "hadm_id"]

    cohort_keys = set(map(tuple, cohort[keys].values))
    label_keys = set(map(tuple, labels[keys].values))

    if cohort_keys != label_keys:
        raise ValueError("Test cohort and labels do not match")

    if not labels["human_label"].isin(["0", "1", "-1"]).all():
        raise ValueError("Invalid human labels")
    review_effort(labels)

    cohort = cohort.drop(
        columns=["human_label", "reviewer", "review_seconds"],
        errors="ignore"
    )

    merged = cohort.merge(
        labels,
        on=keys,
        validate="one_to_one"
    )

    merged[HUMAN_LABEL_COLUMN] = merged["human_label"]

    output = base / "labeled_test_cohort.csv"

    merged.to_csv(output, index=False)

    patients, _ = recover_icd_versions(
        output,
        diagnosis_file
    )

    references = [
        ReferenceLabel(
            patient_id=row["subject_id"],
            label=int(row["human_label"]),
            human_review_seconds=(float(row["review_seconds"]) if row["review_seconds"].strip() else None)
        )
        for _, row in merged.iterrows()
        if row["human_label"] in {"0", "1"}
    ]

    if not references:
        raise ValueError("No binary reference labels")

    if {p.patient_id for p in patients} != {
        r.patient_id for r in references
    }:
        raise ValueError("Patient and reference mismatch")

    print("Selected test patients:", len(merged))
    print("Evaluable patients:", len(references))
    print(
        "Uncertain exclusions:",
        len(merged) - len(references)
    )

    return patients, references


def load_stratified_patients(diagnosis_file, *, base=Path("data/processed")):

    development_file = base / "stratified_development.csv"
    test_file = base / "stratified_test.csv"

    development = pd.read_csv(
        development_file,
        dtype=str,
        keep_default_na=False
    )

    test = pd.read_csv(
        test_file,
        dtype=str,
        keep_default_na=False
    )

    for dataset in [development, test]:
        for column in ("subject_id", "hadm_id"):
            dataset[column] = dataset[column].str.strip()
            if dataset[column].eq("").any():
                raise ValueError("Missing patient or admission identifier")

        if dataset["subject_id"].duplicated().any():
            raise ValueError("Duplicate patients detected")

        if dataset["subject_id"].str.strip().eq("").any():
            raise ValueError("Missing patient ID")

        numeric_labels = pd.to_numeric(
            dataset[HUMAN_LABEL_COLUMN],
            errors="raise"
        )

        if not numeric_labels.isin([0, 1]).all():
            raise ValueError("Invalid binary labels")

    development_ids = set(development["subject_id"])
    test_ids = set(test["subject_id"])

    if development_ids & test_ids:
        raise ValueError("Development and test overlap")

    if development.empty or test.empty:
        raise ValueError("Stratified development and test sets must be nonempty")

    patients, references = recover_icd_versions(
        test_file,
        diagnosis_file
    )

    if {p.patient_id for p in patients} != test_ids:
        raise ValueError("Patient mismatch")

    if {r.patient_id for r in references} != test_ids:
        raise ValueError("Reference label mismatch")

    print("\nSTRATIFIED DATASET LOADED")
    print("Development patients:", len(development))
    print("Test patients:", len(test))
    print("Patient overlap:", 0)

    return patients, references

def main(argv=None):

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stratified",
        action="store_true",
        help="Evaluate using the stratified HW1 test set"
    )

    parser.add_argument(
        "--diagnoses",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--dictionary",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--excel",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--medications", "--excel_medications", dest="excel_medications",
        help="Mapped CSV or CSV.gz export, required for full LLM evaluation",
        type=Path
    )

    parser.add_argument(
        "--radiology", "--excel_radiology", dest="excel_radiology",
        help="Mapped CSV or CSV.gz export, required for full LLM evaluation",
        type=Path
    )

    parser.add_argument(
        "--procedures", "--excel_procedures", dest="excel_procedures",
        help="Mapped CSV or CSV.gz export, required for full LLM evaluation",
        type=Path
    )

    parser.add_argument(
        "--procedure-dictionary", "--excel_procedures_dict", dest="excel_procedures_dict",
        help="Mapped CSV or CSV.gz export, required for full LLM evaluation",
        type=Path
    )

    parser.add_argument(
        "--notes", "--excel_notes", dest="excel_notes",
        help="Mapped CSV or CSV.gz export, required for full LLM evaluation",
        type=Path
    )

    parser.add_argument(
        "--baseline-only",
        action="store_true"
    )

    parser.add_argument("--local-model")

    parser.add_argument(
        "--local-url",
        default="http://127.0.0.1:8000"
    )

    parser.add_argument(
        "--approved-local",
        action="store_true"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--ambiguity-lower",
        type=float,
        default=0.35
    )

    parser.add_argument(
        "--ambiguity-upper",
        type=float,
        default=0.65
    )

    parser.add_argument("--medication-column", choices=("medication", "drug"), default="medication")
    parser.add_argument("--parallel-agents", action="store_true",
                        help="Run four specialist calls concurrently; backend must support concurrency")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args(argv)

    if not args.baseline_only:

        if not args.local_model or not args.approved_local:

            parser.error(
                "Full evaluation requires an approved local model"
            )

        if not all((args.excel_procedures, args.excel_radiology, args.excel_medications,
                    args.excel_notes, args.excel_procedures_dict)):
            parser.error("Full evaluation requires procedures, radiology, medications, notes, and procedure dictionary exports")

    # Load the selected evaluation dataset
    if args.stratified:

        patients, references = load_stratified_patients(
            args.diagnoses, base=args.data_dir
        )

    else:

        patients, references = load_test_patients(
            args.diagnoses, base=args.data_dir
        )

    # Build the ICD diagnosis code set
    positive_codes = build_icd_code_set(
        args.excel,
        args.dictionary
    )

    # Initialize the ICD baseline
    models = [
        ICDBaseline(
            positive_codes,
            code_set_version="hw1-adrd-sd-ccw-provisional-v1"
        )
    ]

    if not args.baseline_only:
        patients = attach_patient_evidence(
            patients, procedures_file=args.excel_procedures, radiology_file=args.excel_radiology,
            medication_file=args.excel_medications, notes_file=args.excel_notes,
            procedure_dictionary=args.excel_procedures_dict, medication_column=args.medication_column,
        )

        client = create_client(
            "local",
            local_config=LocalConfig(
                model=args.local_model,
                approved=args.approved_local,
                base_url=args.local_url
            )
        )

        models.extend([
            SingleLLM(
                client,
                threshold=args.threshold
            ),
            MultiAgent(client, threshold=args.threshold, parallel=args.parallel_agents),
            AdaptiveAgent(
                client,
                lower=args.ambiguity_lower,
                upper=args.ambiguity_upper,
                threshold=args.threshold,
                parallel=args.parallel_agents,
            )
        ])

    # Evaluate every model on the same patients
    results = {}

    for model in models:

        print(f"\nEvaluating {model.name}...")

        predictions = [model.predict(patient) for patient in patients]

        results[model.name] = evaluate(
            references,
            predictions
        )

    # Report observed cohort sizes rather than hardcoded historical counts.
    cohort_name = "stratified_test.csv" if args.stratified else "test_cohort.csv"
    selected = pd.read_csv(args.data_dir / cohort_name, dtype=str, keep_default_na=False)
    report = {
        "data_version": (
            "hw1-retrospective-stratified-v1"
            if args.stratified
            else "independent-test-cohort-v1"
        ),
        "sampling": (
            "retrospective stratified HW1 split" if args.stratified
            else "independent cohort from supplied sampling frame; see sampling_groups"
        ),
        "selected_patients": len(selected),
        "evaluated_patients": len(references),
        "uncertain_exclusions": len(selected) - len(references),
        "evidence_scope": "selected admission, retrospective; no prospective timestamp cutoff",
        "input_policy": "same evidence for single, multi, and adaptive; ICD uses diagnosis codes only",
        "sampling_groups": (selected["sampling_group"].value_counts().to_dict()
                            if "sampling_group" in selected else None),
        "models": {
            model.name: model.describe()
            for model in models
        },
        "results": results
    }

    # Include additional information for the stratified split
    if args.stratified:

        report["development_patients"] = len(pd.read_csv(
            args.data_dir / "stratified_development.csv", usecols=["subject_id"], dtype=str))

        report["reference_source"] = (
            "Existing HW1 annotations"
        )

        report["prior_data_exposure"] = (
            "Retrospective HW1 split; independence from prior development exposure is not established"
        )
    else:
        report["cohort_annotation_effort"] = review_effort(pd.read_csv(
            args.data_dir / "test_reference_labels.csv", dtype=str, keep_default_na=False))

    # Choose the appropriate output filename
    if args.stratified:

        filename = (
            "stratified_icd_baseline_results.json"
            if args.baseline_only
            else "stratified_experiment_results.json"
        )

    else:

        filename = (
            "test_icd_baseline_results.json"
            if args.baseline_only
            else "final_experiment_results.json"
        )

    output = args.data_dir / filename

    with open(output, "w") as f:

        json.dump(
            report,
            f,
            indent=2,
            allow_nan=False
        )

    print(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        )
    )

    print("\nSaved results:", output)


if __name__ == "__main__":
    main()
