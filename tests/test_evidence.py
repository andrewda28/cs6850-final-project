import csv
import gzip

import pytest

from src.evidence import (
    DETAIL_COLUMNS, ENCOUNTER_COLUMNS, MEDICATION_COLUMNS, NOTE_COLUMNS,
    PROCEDURE_COLUMNS, EvidenceSources, enrich_patients,
)
from src.schemas import Patient


def write_table(path, columns, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def test_evidence_uses_both_keys_and_formats_all_modalities(tmp_path):
    notes = write_table(tmp_path / "notes.csv.gz", ENCOUNTER_COLUMNS + NOTE_COLUMNS, [
        ("p", "a", "n2", "02", "invented later note"),
        ("other", "a", "x", "01", "wrong subject"),
        ("p", "other", "y", "01", "wrong admission"),
        ("p", "", "z", "01", "unlinked note"),
        ("p", "a", "n1", "01", "invented earlier note"),
    ])
    details = write_table(tmp_path / "details.csv", DETAIL_COLUMNS, [
        ("p", "n1", 10, "invented field", "ten"),
        ("p", "n1", 2, "invented field", "two"),
        ("p", "y", 1, "ignore", "unselected note"),
    ])
    meds = write_table(tmp_path / "meds.csv", ENCOUNTER_COLUMNS + MEDICATION_COLUMNS, [
        ("p", "a", "01", "", "SYNTH drug", "1", "SYNTH unit", "SYNTH route"),
    ])
    procedures = write_table(tmp_path / "procedures.csv", ENCOUNTER_COLUMNS + PROCEDURE_COLUMNS, [
        ("p", "a", "10", "SYNTH_PROC"),
    ])
    sources = EvidenceSources(medications=meds, radiology=notes, notes=notes, procedures=procedures,
                              discharge_detail=details)
    patients, coverage = enrich_patients((Patient("p", clinical_text="old export"), Patient("q")),
                                         {"p": "a", "q": "b"}, sources)
    assert patients[0].clinical_text == (
        "charttime: 01\ninvented earlier note\ninvented field: two\ninvented field: ten"
        "\n\ncharttime: 02\ninvented later note"
    )
    assert patients[0].radiology_text == "charttime: 01\ninvented earlier note\n\ncharttime: 02\ninvented later note"
    assert "SYNTH drug" in patients[0].medication_text
    assert patients[0].procedure_text == "icd_version: 10 | icd_code: SYNTH_PROC"
    assert patients[1] == Patient("q")
    assert coverage["clinical_text"] == {
        "source": "source_table", "patients_with_evidence": 1, "note_details": True,
    }
    assert coverage["patients_without_specialist_evidence"] == 1
    assert enrich_patients(patients, {"p": "a", "q": "b"}, sources) == (patients, coverage)


def test_missing_sources_preserve_export_note(tmp_path):
    (patient,), coverage = enrich_patients((Patient("p", clinical_text="invented"),), {"p": "a"}, EvidenceSources())
    assert patient.clinical_text == "invented"
    assert coverage["procedure_text"] == {"source": "unavailable", "patients_with_evidence": 0}


def test_evidence_validates_mapping_schema_and_detail_owner(tmp_path):
    patients, admissions = (Patient("p"),), {"p": "a"}
    with pytest.raises(ValueError, match="mapping mismatch"):
        enrich_patients(patients * 2, admissions, EvidenceSources())
    invalid = write_table(tmp_path / "invalid.csv", ("subject_id",), [])
    with pytest.raises(ValueError, match="columns"):
        enrich_patients(patients, admissions, EvidenceSources(notes=invalid))
    notes = write_table(tmp_path / "notes.csv", ENCOUNTER_COLUMNS + NOTE_COLUMNS, [
        ("p", "a", "note", "01", "invented note"),
    ])
    details = write_table(tmp_path / "details.csv", DETAIL_COLUMNS, [
        ("wrong", "note", 1, "invented", "invented"),
    ])
    with pytest.raises(ValueError, match="patient does not match"):
        enrich_patients(patients, admissions, EvidenceSources(notes=notes, discharge_detail=details))
