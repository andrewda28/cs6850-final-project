import pytest

from src.evidence_policy import prepare_evidence
from src.llm_client import LocalClient, LocalConfig
from src.models import MultiAgent, SingleLLM
from src.schemas import Patient
from src.synthetic import SYNTHETIC_POSITIVE


def prepare(patients, *, policy="bounded", limit=4096):
    client = LocalClient(LocalConfig("synthetic-model", approved=True, context_tokens=limit))
    return prepare_evidence(patients, client, SingleLLM(client), MultiAgent(client), policy=policy)


def test_aggregate_reports_prompt_categories_and_unique_patients():
    patients = (
        Patient("invented-private-one", clinical_text="a" * 5000, medication_text="b" * 5000),
        Patient("invented-private-two", radiology_text="c" * 5000),
        Patient("invented-private-three", clinical_text="invented short note"),
    )
    selected, report = prepare(patients, policy="full")
    assert selected == patients
    assert report["before"] == report["after"]
    assert report["before"]["distinct_patients_over_budget"] == 2
    categories = report["before"]["categories"]
    assert categories["integrated"]["prompts_over_budget"] == 2
    assert categories["clinical_text"]["prompts_over_budget"] == 1
    assert categories["medication_text"]["min_over_budget_size"] > 5000
    assert categories["radiology_text"]["max_estimated_size"] > 5000
    assert "invented-private" not in str(report)
    assert "invented short note" not in str(report)


def test_bounded_evidence_is_shared_deterministic_and_keeps_all_cases():
    notes = "\n\n".join([
        "Invented opening.", "x" * 1000, "Invented patient denies memory loss.",
        "é" * 2200, 'Invented patient reports confusion after "storm".', "Invented ending.",
    ])
    patients = (
        Patient("synthetic-one", (SYNTHETIC_POSITIVE,), notes, "Invented Rx"),
        Patient("synthetic-two", clinical_text="short", radiology_text="imaginary finding"),
        Patient("synthetic-three"),
    )
    selected, report = prepare(patients)
    assert (selected, report) == prepare(patients)
    assert tuple(p.patient_id for p in selected) == tuple(p.patient_id for p in patients)
    assert selected[0].diagnoses == patients[0].diagnoses
    assert selected[0].medication_text == "Invented Rx"
    text = selected[0].clinical_text
    for phrase in ("Invented opening.", "denies memory loss", 'confusion after "storm"', "Invented ending."):
        assert phrase in text
    assert selected[1:] == patients[1:]
    assert report["patients_changed"] == 1
    assert report["modality_reductions"]["clinical_text"]["net_utf8_bytes_removed"] > 0
    assert report["before"]["distinct_patients_over_budget"] == 1
    assert report["after"]["distinct_patients_over_budget"] == 0
    assert max(entry["max_estimated_size"] for entry in report["after"]["categories"].values()) <= 4096


def test_bounded_preserves_all_present_modalities_with_utf8_and_json_escapes():
    text = 'é\\\t"🦉' * 2000
    (selected,), report = prepare((Patient("synthetic", (), text, text, text, text),))
    assert all(getattr(selected, field).strip() for field, _ in MultiAgent.specialist_prompts)
    assert report["after"]["distinct_patients_over_budget"] == 0


def test_bounded_rejects_diagnoses_that_alone_exceed_the_context_limit():
    from src.schemas import DiagnosisCode

    with pytest.raises(ValueError):
        prepare((Patient("synthetic", (DiagnosisCode("SYNTH", "x" * 10000),), "invented note"),))
