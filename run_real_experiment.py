
import argparse
import json
from pathlib import Path

import pandas as pd

from build_icd_code_set import build_icd_code_set
from recover_icd_versions import recover_icd_versions

from src.data_loader import HUMAN_LABEL_COLUMN
from src.schemas import ReferenceLabel
from src.evaluation import evaluate
from src.llm_client import LocalConfig, create_client

from src.models import (
    ICDBaseline,
    SingleLLM,
    MultiAgent,
    AdaptiveAgent
)


def load_test_patients(diagnosis_file):

    base = Path("data/processed")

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
        dtype=str
    )

    if len(cohort) != 50 or len(labels) != 50:
        raise ValueError("Expected 50 reviewed patients")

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
            human_review_seconds=float(row["review_seconds"])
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


def load_stratified_patients(diagnosis_file):

    base = Path("data/processed")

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

    if len(development) != 203 or len(test) != 51:
        raise ValueError("Unexpected stratified dataset size")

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

def load_specific_patient_data(procedures_file, radiology_file, medication_file, notes_file):
    procedures_all = pd.read_csv(
        procedures_file,
        usecols=[
        "subject_id",
        "hadm_id",
        "icd_code", 
        "icd_version"
            ], 
        dtype=str,
        keep_default_na=False
    )

    radiology_all = pd.read_csv(
        radiology_file,
        usecols=[
        "subject_id",
        "hadm_id",
        "text"
            ],
        dtype=str,
        keep_default_na=False
    )

    medication_all = pd.read_csv(
        medication_file,
        usecols=[
        "subject_id",
        "hadm_id",
        "medication"
            ],
        dtype=str,
        keep_default_na=False
    )

    notes_all = pd.read_csv(
        notes_file,
        usecols=[
        "subject_id",
        "hadm_id",
        "text"
            ],
        dtype=str,
        keep_default_na=False
    )
    return procedures_all, radiology_all, medication_all, notes_all
    
from dataclasses import dataclass

@dataclass
class PatientFragment:
    medication_text: str
    radiology_text: str
    procedure_text: str
    notes_text: str
    
def find_specific_patient_data(patient, procedures_all, radiology_all, medication_all, notes_all) -> PatientFragment:
    patient_id = str(patient.patient_id)

    procedure_rows = procedures_all[
        procedures_all["subject_id"].astype(str) == patient_id
    ]

    radiology_rows = radiology_all[
        radiology_all["subject_id"].astype(str) == patient_id
    ]

    medication_rows = medication_all[
        medication_all["subject_id"].astype(str) == patient_id
    ]

    notes_rows = notes_all[
        notes_all["subject_id"].astype(str) == patient_id
    ]

    patient_data = PatientFragment(
        medication_text=medication_rows.to_string(index=False),
        radiology_text=radiology_rows.to_string(index=False),
        procedure_text=procedure_rows.to_string(index=False),
        notes_text=notes_rows.to_string(index=False)
    )
    return patient_data

def main():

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
        "--excel_medications",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--excel_radiology",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--excel_procedures",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--excel_procedures_dict",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--excel_notes",
        required=True,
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

    args = parser.parse_args()

    if not args.baseline_only:

        if not args.local_model or not args.approved_local:

            parser.error(
                "Full evaluation requires an approved local model"
            )

    # Load the selected evaluation dataset
    if args.stratified:

        patients, references = load_stratified_patients(
            args.diagnoses
        )

    else:

        patients, references = load_test_patients(
            args.diagnoses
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

    #Load the patient data 
    procedures_all, radiology_all, medication_all, notes_all = (
        load_specific_patient_data(
            args.excel_procedures,
            args.excel_radiology,
            args.excel_medications,
            args.excel_notes
        )
    )

    #Merge Procedures with ICD codes 
    procedure_dictionary = pd.read_csv(
    args.excel_procedures_dict,
    dtype=str,
    keep_default_na=False
        )

    procedures_all = procedures_all.merge(
    procedure_dictionary,
    on=["icd_code", "icd_version"],
    how="left"
        )

    # Initialize the LLM-based approaches
    if not args.baseline_only:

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
            MultiAgent(
                client,
                threshold=args.threshold
            ),
            AdaptiveAgent(
                client,
                lower=args.ambiguity_lower,
                upper=args.ambiguity_upper,
                threshold=args.threshold
            )
        ])

    # Evaluate every model on the same patients
    results = {}

    for model in models:

        print(f"\nEvaluating {model.name}...")

        predictions = []

            for patient in patients:
            
                if isinstance(model, MultiAgent):
            
                    patient_fragment = find_specific_patient_data(
                        patient,
                        procedures_all,
                        radiology_all,
                        medication_all,
                        notes_all
                    )
            
                    prediction = model.predict(
                        patient,
                        patient_fragment
                    )
            
                else:
            
                    prediction = model.predict(patient)
            
                predictions.append(prediction)

        results[model.name] = evaluate(
            references,
            predictions
        )

    # Build the experiment report
    report = {
        "data_version": (
            "hw1-retrospective-stratified-v1"
            if args.stratified
            else "independent-test-cohort-v1"
        ),
        "sampling": (
            "80/20 stratified HW1 split"
            if args.stratified
            else "25 positive-enriched and 25 negative-enriched"
        ),
        "selected_patients": (
            51 if args.stratified else 50
        ),
        "evaluated_patients": len(references),
        "uncertain_exclusions": (
            51 if args.stratified else 50
        ) - len(references),
        "models": {
            model.name: model.describe()
            for model in models
        },
        "results": results
    }

    # Include additional information for the stratified split
    if args.stratified:

        report["development_patients"] = 203

        report["pre_split_uncertain_exclusions"] = 33

        report["reference_source"] = (
            "Existing HW1 annotations"
        )

        report["split_seed"] = 6850

        report["prior_data_exposure"] = (
            "ICD baseline previously evaluated on full HW1 dataset; "
            "LLM development exposure not yet confirmed"
        )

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

    output = Path("data/processed") / filename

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
