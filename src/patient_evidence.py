"""Stream the team's explicitly mapped CSV exports for selected admissions only.

This is retrospective admission-level evidence. It does not implement a
prospective timestamp cutoff. Source column mappings require team verification.
"""

import csv
import gzip
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from src.schemas import Patient, PatientEvidence
from src.validation import index_unique


def _rows(path: str | Path, required: set[str]):
    previous_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous_limit, 16 * 1024 * 1024))
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = reader.fieldnames
            if not fields or len(fields) != len(set(fields)) or not required <= set(fields):
                raise ValueError("Evidence export has missing or duplicate required columns")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Evidence export contains a malformed row")
                yield row
    except (OSError, UnicodeError, csv.Error):
        raise ValueError("Unable to read evidence export") from None
    finally:
        csv.field_size_limit(previous_limit)


def attach_patient_evidence(
    patients: Iterable[Patient], *, procedures_file: str | Path, radiology_file: str | Path,
    medication_file: str | Path, notes_file: str | Path, procedure_dictionary: str | Path,
    medication_column: str = "medication",
) -> tuple[Patient, ...]:
    """Attach evidence by BOTH subject and admission, never serialize identifier columns.

    Use the source medication column explicitly (e.g. medication or drug). Only
    allowlisted evidence columns enter prompts; annotations and arbitrary source
    fields are ignored. CSV/gzip rows stream into the selected encounter buckets.
    """
    cohort = tuple(patients)
    index_unique(cohort)
    if not cohort or any(p.admission_id is None for p in cohort):
        raise ValueError("Evidence attachment requires a nonempty cohort with admission IDs")
    if medication_column not in {"medication", "drug"}:
        raise ValueError("Medication column must be explicitly mapped to medication or drug")
    selected = {(p.patient_id, p.admission_id) for p in cohort}
    buckets = {key: {name: [] for name in ("medication_text", "radiology_text", "procedure_text", "notes_text")}
               for key in selected}

    dictionary = {}
    for row in _rows(procedure_dictionary, {"icd_code", "icd_version", "long_title"}):
        key = (row["icd_code"].strip(), row["icd_version"].strip())
        if not all(key) or key in dictionary:
            raise ValueError("Procedure dictionary has missing or duplicate code/version keys")
        dictionary[key] = row["long_title"].strip()

    sources = (
        (procedures_file, "procedure_text", {"icd_code", "icd_version"}),
        (radiology_file, "radiology_text", {"text"}),
        (medication_file, "medication_text", {medication_column}),
        (notes_file, "notes_text", {"text"}),
    )
    for path, field_name, fields in sources:
        for row in _rows(path, {"subject_id", "hadm_id"} | fields):
            key = (row["subject_id"].strip(), row["hadm_id"].strip())
            if key not in selected:
                continue
            if field_name == "procedure_text":
                code, version = row["icd_code"].strip(), row["icd_version"].strip()
                if not code or version not in {"9", "10"}:
                    raise ValueError("Invalid selected procedure code or version")
                title = dictionary.get((code, version))
                if not title:
                    raise ValueError("Selected procedure has no dictionary description")
                text = f"ICD-{version} {code}: {title}"
            else:
                text = row[medication_column if field_name == "medication_text" else "text"].strip()
            if text:
                buckets[key][field_name].append(text)

    enriched = []
    for patient in cohort:
        fields = buckets[(patient.patient_id, patient.admission_id)]
        # Keep the cohort's reviewed discharge-note selection available to every
        # LLM workflow, even when an additional notes export has no matching rows.
        if patient.clinical_text.strip():
            fields["notes_text"].insert(0, patient.clinical_text)
        evidence = PatientEvidence(**{name: "\n\n".join(dict.fromkeys(texts)) for name, texts in fields.items()})
        enriched.append(replace(patient, evidence=evidence))
    return tuple(enriched)
