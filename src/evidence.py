"""Stream source evidence for the cohort's selected admissions."""

import csv
import gzip
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from src.schemas import Patient

ENCOUNTER_COLUMNS = ("subject_id", "hadm_id")
MEDICATION_COLUMNS = ("starttime", "stoptime", "drug", "dose_val_rx", "dose_unit_rx", "route")
PROCEDURE_COLUMNS = ("icd_version", "icd_code")
NOTE_COLUMNS = ("note_id", "charttime", "text")
DETAIL_COLUMNS = ("subject_id", "note_id", "field_ordinal", "field_name", "field_value")


def csv_rows(path: Path, columns: tuple[str, ...]) -> Iterator[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    previous_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous_limit, 16 * 1024 * 1024))
        with opener(path, "rt", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, strict=True)
            headers = reader.fieldnames or []
            if len(headers) != len(set(headers)) or not set(columns) <= set(headers):
                raise ValueError("Evidence or diagnosis table has missing or duplicate columns")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Malformed evidence or diagnosis CSV row")
                yield row
    except (OSError, UnicodeError, csv.Error, EOFError):
        raise ValueError("Unable to read evidence or diagnosis CSV") from None
    finally:
        csv.field_size_limit(previous_limit)


@dataclass(frozen=True)
class EvidenceSources:
    medications: Path | None = None
    radiology: Path | None = None
    notes: Path | None = None
    procedures: Path | None = None
    radiology_detail: Path | None = None
    discharge_detail: Path | None = None


def _modality(
    path: Path, admissions: Mapping[str, str], columns: tuple[str, ...],
    *, detail_path: Path | None = None,
) -> dict[str, str]:
    records = defaultdict(list)
    note_owners = {}
    for row in csv_rows(path, ENCOUNTER_COLUMNS + columns):
        subject, admission = (row[name].strip() for name in ENCOUNTER_COLUMNS)
        if not admission or admissions.get(subject) != admission:
            continue
        if columns == NOTE_COLUMNS:
            note_id = row["note_id"].strip()
            if not note_id or note_id in note_owners:
                raise ValueError("Duplicate or missing selected note ID")
            note_owners[note_id] = subject
            if row["text"].strip():
                records[subject].append((row["charttime"], note_id, row["text"]))
        elif row["drug" if columns == MEDICATION_COLUMNS else "icd_code"].strip():
            if columns == PROCEDURE_COLUMNS and row["icd_version"].strip() not in {"9", "10"}:
                raise ValueError("Invalid selected procedure code version")
            records[subject].append(tuple(row[name] for name in columns))

    details = defaultdict(list)
    detail_keys = set()
    if detail_path is not None:
        for row in csv_rows(detail_path, DETAIL_COLUMNS):
            note_id = row["note_id"].strip()
            if note_id not in note_owners:
                continue
            if row["subject_id"].strip() != note_owners[note_id]:
                raise ValueError("Note detail patient does not match selected note")
            name, value = row["field_name"], row["field_value"]
            try:
                ordinal = int(row["field_ordinal"])
            except ValueError:
                raise ValueError("Invalid selected note detail ordinal") from None
            key = (note_id, name, ordinal)
            if key in detail_keys:
                raise ValueError("Duplicate selected note detail")
            detail_keys.add(key)
            details[note_id].append((name, ordinal, value))

    def format_record(record: tuple[str, ...]) -> str:
        if columns == NOTE_COLUMNS:
            time, note_id, note = record
            extras = [f"{name}: {value}" for name, _, value in sorted(details[note_id])]
            return "\n".join([f"charttime: {time}", note, *extras])
        return " | ".join(f"{name}: {value}" for name, value in zip(columns, record) if value.strip())

    return {
        subject: "\n\n".join(format_record(record) for record in sorted(rows))
        for subject, rows in records.items()
    }


def enrich_patients(
    patients: Sequence[Patient], admissions: Mapping[str, str], sources: EvidenceSources,
) -> tuple[tuple[Patient, ...], dict]:
    """Use exactly one preselected admission per patient, matching the HW1 contract."""
    ids = {patient.patient_id for patient in patients}
    if len(ids) != len(patients) or set(admissions) != ids or any(not value.strip() for value in admissions.values()):
        raise ValueError("Patient and admission mapping mismatch")
    if len(set(admissions.values())) != len(admissions):
        raise ValueError("Selected admission assigned to multiple patients")
    if (sources.radiology_detail and not sources.radiology) or (sources.discharge_detail and not sources.notes):
        raise ValueError("A note detail table requires its corresponding note table")

    coverage = {}
    enriched = tuple(patients)
    for field, path, columns, detail in (
        ("clinical_text", sources.notes, NOTE_COLUMNS, sources.discharge_detail),
        ("medication_text", sources.medications, MEDICATION_COLUMNS, None),
        ("radiology_text", sources.radiology, NOTE_COLUMNS, sources.radiology_detail),
        ("procedure_text", sources.procedures, PROCEDURE_COLUMNS, None),
    ):
        if path is None:
            coverage[field] = {
                "source": "cohort_export" if field == "clinical_text" else "unavailable",
                "patients_with_evidence": sum(bool(getattr(patient, field).strip()) for patient in enriched),
            }
            continue
        texts = _modality(path, admissions, columns, detail_path=detail)
        enriched = tuple(replace(patient, **{field: texts.get(patient.patient_id, "")}) for patient in enriched)
        coverage[field] = {"source": "source_table", "patients_with_evidence": len(texts), "note_details": detail is not None}
    coverage["patients_without_specialist_evidence"] = sum(
        not any(getattr(patient, field).strip() for field in (
            "clinical_text", "medication_text", "radiology_text", "procedure_text",
        ))
        for patient in enriched
    )
    return enriched, coverage
