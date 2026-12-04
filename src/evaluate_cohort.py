"""Align frozen independent cohort rows and reference labels in memory."""

from recover_icd_versions import resolve_diagnoses
from src.data_loader import HUMAN_LABEL_COLUMN, REQUIRED_COLUMNS, load_hw1_rows
from src.evidence import ENCOUNTER_COLUMNS, csv_rows
from src.schemas import ReferenceLabel, nonnegative


def annotation_effort(base):
    values = []
    for row in csv_rows(base / "test_reference_labels.csv", ("review_seconds",)):
        raw = row["review_seconds"].strip()
        value = float(raw) if raw else None
        if value is not None:
            nonnegative(value, "review_seconds")
        values.append(value)
    unknown = sum(value is None for value in values)
    return {"n_reviewed_patients": len(values), "patients_with_unknown_effort": unknown,
            "seconds_total": None if unknown else sum(values)}


def _index_encounters(rows):
    indexed = {}
    subjects = set()
    for row in rows:
        key = tuple(row[name].strip() for name in ENCOUNTER_COLUMNS)
        if not all(key) or key[0] in subjects:
            raise ValueError("Missing encounter identity or duplicate patient")
        subjects.add(key[0])
        indexed[key] = row
    return indexed


def load_independent(diagnosis_file, base):
    cohort = _index_encounters(csv_rows(base / "test_cohort.csv", tuple(sorted(REQUIRED_COLUMNS - {HUMAN_LABEL_COLUMN}))))
    labels = _index_encounters(csv_rows(base / "test_reference_labels.csv", ENCOUNTER_COLUMNS + ("human_label", "review_seconds")))
    if not cohort or cohort.keys() != labels.keys():
        raise ValueError("Expected matching nonempty cohort and reference encounters")
    exclusions = {row["subject_id"].strip() for row in csv_rows(base / "development_exclusions.csv", ("subject_id",))}
    if not exclusions or "" in exclusions or any(subject in exclusions for subject, _ in cohort):
        raise ValueError("Missing development exclusions or test leakage")
    if any(row["human_label"].strip() not in {"0", "1", "-1"} for row in labels.values()):
        raise ValueError("Independent review labels must be 0, 1, or -1")
    annotation_effort(base)
    hw1 = load_hw1_rows({**row, HUMAN_LABEL_COLUMN: labels[key]["human_label"]} for key, row in cohort.items())
    patients, _ = resolve_diagnoses(hw1, diagnosis_file)
    references = {}
    for (subject, _), row in labels.items():
        label = int(row["human_label"])
        if label in {0, 1}:
            seconds = row["review_seconds"].strip()
            references[subject] = ReferenceLabel(subject, label, float(seconds) if seconds else None)
    if not references or {patient.patient_id for patient in patients} != references.keys():
        raise ValueError("Patient and binary reference mismatch")
    return patients, tuple(references[p.patient_id] for p in patients), {
        subject: admission for subject, admission in cohort if subject in references
    }
