"""Regression tests use only invented records, source exports, and LLM responses."""

import csv
import gzip
import json
from dataclasses import replace
from threading import Barrier, Lock

import pandas as pd
import pytest

import run_real_experiment
from src.data_loader import HUMAN_LABEL_COLUMN
from src.llm_client import LLMResponse
from src.models import AdaptiveAgent, MultiAgent, SingleLLM
from src.patient_evidence import attach_patient_evidence
from src.schemas import DiagnosisCode, Patient, PatientEvidence, Usage


class EvidenceClient:
    def __init__(self, concurrent=False):
        self.calls = []
        self.lock = Lock()
        self.barrier = Barrier(4, timeout=5) if concurrent else None

    def score(self, patient, role):
        with self.lock:
            self.calls.append((patient.clinical_text, role))
        if self.barrier is not None and any(role.startswith(name) for name in MultiAgent.roles):
            self.barrier.wait()
        return LLMResponse(0.5, Usage(10, 2, 1))

    def describe(self):
        return {"backend": "synthetic-test"}


def test_single_multi_and_adaptive_consume_same_evidence():
    evidence = PatientEvidence("invented medication", "invented imaging", "invented procedure", "invented notes")
    patient = Patient("synthetic-p", clinical_text="old fixture", admission_id="synthetic-a", evidence=evidence)
    client = EvidenceClient()
    assert SingleLLM(client).predict(patient).usage.llm_calls == 1
    assert all(text in client.calls[0][0] for text in evidence.__dict__.values())
    assert MultiAgent(client).predict(patient).usage.llm_calls == 4
    assert {text for text, _ in client.calls[1:]} == set(evidence.__dict__.values())
    client.calls.clear()
    result = AdaptiveAgent(client).predict(patient)
    assert result.route == "single_to_multi"
    assert result.usage == Usage(50, 10, 5)
    assert {text for text, _ in client.calls[1:]} == set(evidence.__dict__.values())


def test_parallel_specialists_really_run_concurrently_and_count_every_call():
    client = EvidenceClient(concurrent=True)
    result = MultiAgent(client, parallel=True).predict(Patient("synthetic-p"))
    assert result.usage == Usage(40, 8, 4)
    assert result.score == 0.5
    assert len(client.calls) == 4
    description = MultiAgent(client).describe()
    assert len(description["roles"]) == 4
    assert sum(description["weights"]) == 1


def write_csv(path, rows, fields=None):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def evidence_files(tmp_path):
    sources = {}
    for name, column, value in [("procedures", "icd_code", "SYNTH_PROC"),
                                ("radiology", "text", "invented imaging"),
                                ("medication", "medication", "invented medication"),
                                ("notes", "text", "invented note")]:
        rows = []
        for patient_id, admission, text in [("synthetic-p", "synthetic-a", value),
                                           ("synthetic-p", "synthetic-future", "MUST_NOT_USE_OTHER_ADMISSION"),
                                           ("synthetic-other", "synthetic-a", "MUST_NOT_USE_OTHER_PATIENT")]:
            row = {"subject_id": patient_id, "hadm_id": admission, column: text,
                   "reviewer_reasoning": "MUST_NOT_USE_ANNOTATION"}
            if name == "procedures":
                row["icd_version"] = "10"
            rows.append(row)
        sources[f"{name}_file"] = write_csv(tmp_path / f"{name}.csv.gz", rows)
    sources["procedure_dictionary"] = write_csv(tmp_path / "procedure_dict.csv", [
        {"icd_code": "SYNTH_PROC", "icd_version": "10", "long_title": "Invented procedure description"}])
    return sources


def test_evidence_is_admission_scoped_allowlisted_and_not_truncated(evidence_files):
    original = "Synthetic discharge " + "x" * 10000
    patient = Patient("synthetic-p", clinical_text=original, admission_id="synthetic-a")
    enriched, = attach_patient_evidence([patient], **evidence_files)
    text = enriched.evidence.combined_text()
    assert original in text
    assert "invented note" in text
    assert "invented medication" in text
    assert "Invented procedure description" in text
    assert "MUST_NOT_USE" not in text
    assert "synthetic-p" not in text and "synthetic-a" not in text
    missing, = attach_patient_evidence([replace(patient, admission_id="synthetic-absent")], **evidence_files)
    assert not missing.evidence.medication_text
    assert missing.evidence.notes_text == original
    with pytest.raises(ValueError, match="admission"):
        attach_patient_evidence([Patient("synthetic-p")], **evidence_files)
    with pytest.raises(ValueError, match="Duplicate"):
        attach_patient_evidence([patient, patient], **evidence_files)


def test_evidence_rejects_missing_columns_and_duplicate_dictionary(evidence_files):
    patient = Patient("synthetic-p", admission_id="synthetic-a")
    write_csv(evidence_files["procedure_dictionary"], [
        {"icd_code": "SYNTH_PROC", "icd_version": "10", "long_title": "invented"}] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        attach_patient_evidence([patient], **evidence_files)
    write_csv(evidence_files["procedure_dictionary"], [{"wrong_column": "synthetic"}])
    with pytest.raises(ValueError, match="required columns"):
        attach_patient_evidence([patient], **evidence_files)


@pytest.fixture
def real_runner_inputs(tmp_path):
    # Exercise the real-file workflow using a small, entirely synthetic cohort.
    base = tmp_path / "processed"
    base.mkdir()
    cohort = pd.DataFrame({
        "subject_id": ["synthetic-p", "synthetic-q", "synthetic-u"],
        "hadm_id": ["synthetic-a", "synthetic-b", "synthetic-c"],
        "text": ["Invented discharge"] * 3, "all_icd_codes": ["SYNTH_DX"] * 3,
    })
    cohort.to_csv(base / "test_cohort.csv", index=False)
    labels = cohort[["subject_id", "hadm_id"]].copy()
    labels["human_label"] = [1, 0, -1]
    labels["review_seconds"] = [60, 60, 60]
    labels.to_csv(base / "test_reference_labels.csv", index=False)
    pd.DataFrame({"subject_id": ["synthetic-dev"]}).to_csv(base / "development_exclusions.csv", index=False)
    rows = [{"subject_id": row.subject_id, "hadm_id": row.hadm_id,
             "icd_code": "SYNTH_DX", "icd_version": "10"} for row in cohort.itertuples()]
    diagnoses = write_csv(tmp_path / "diagnoses.csv.gz", rows)
    dictionary = write_csv(tmp_path / "dictionary.csv", [
        {"icd_code": "SYNTH_DX", "icd_version": "10", "long_title": "Invented condition"}])
    excel = tmp_path / "synthetic_definitions.xlsx"
    pd.DataFrame({"dx code": ["SYNTH_DX"], "code type": ["icd10"], "Notes": ["Invented fixture"]}).to_excel(
        excel, sheet_name="adrd_sd_ccw", index=False)
    return ["--data-dir", str(base), "--diagnoses", str(diagnoses), "--dictionary", str(dictionary), "--excel", str(excel)], base


def test_baseline_only_cli_needs_no_specialist_files(real_runner_inputs):
    args, base = real_runner_inputs
    run_real_experiment.main(args + ["--baseline-only"])
    report = json.loads((base / "test_icd_baseline_results.json").read_text())
    assert set(report["results"]) == {"icd_baseline"}
    assert report["selected_patients"] == 3
    assert report["evaluated_patients"] == 2
    assert report["uncertain_exclusions"] == 1
    assert report["cohort_annotation_effort"]["seconds_total"] == 180
    assert report["results"]["icd_baseline"]["reference_review"]["seconds_total"] == 120


@pytest.mark.parametrize("parallel", [False, True])
def test_full_runner_retains_all_predictions_and_adaptive_evidence(
    real_runner_inputs, evidence_files, monkeypatch, parallel,
):
    args, base = real_runner_inputs
    client = EvidenceClient()
    monkeypatch.setattr(run_real_experiment, "create_client", lambda *a, **k: client)
    flags = {"procedures_file": "--procedures", "radiology_file": "--radiology",
             "medication_file": "--medications", "notes_file": "--notes",
             "procedure_dictionary": "--procedure-dictionary"}
    for key, flag in flags.items():
        args += [flag, str(evidence_files[key])]
    args += ["--approved-local", "--local-model", "synthetic-model"]
    if parallel:
        args += ["--parallel-agents"]
    run_real_experiment.main(args)
    report = json.loads((base / "final_experiment_results.json").read_text())
    assert len(report["results"]) == 4
    assert all(result["n_patients"] == 2 for result in report["results"].values())
    assert report["results"]["multi_agent"]["costs"]["llm_calls"] == 8
    assert report["results"]["adaptive_agent"]["costs"]["llm_calls"] == 10
    assert "MUST_NOT_USE" not in " ".join(text for text, _ in client.calls)
    # Counts and the report must not expose patient-level content or identifiers.
    serialized = json.dumps(report)
    assert "synthetic-p" not in serialized and "Invented discharge" not in serialized


def test_full_cli_requires_modality_inputs_before_loading_any_data():
    with pytest.raises(SystemExit) as error:
        run_real_experiment.main(["--diagnoses", "unused", "--dictionary", "unused", "--excel", "unused",
                                  "--approved-local", "--local-model", "synthetic-model"])
    assert error.value.code == 2


def test_retrospective_report_uses_actual_sizes_and_no_invented_exposure(real_runner_inputs):
    args, base = real_runner_inputs
    cohort = pd.read_csv(base / "test_cohort.csv", dtype=str)
    test = cohort.iloc[:2].copy()
    test[HUMAN_LABEL_COLUMN] = [1, 0]
    development = cohort.iloc[2:].copy()
    development[HUMAN_LABEL_COLUMN] = 1
    test.to_csv(base / "stratified_test.csv", index=False)
    development.to_csv(base / "stratified_development.csv", index=False)
    run_real_experiment.main(args + ["--stratified", "--baseline-only"])
    report = json.loads((base / "stratified_icd_baseline_results.json").read_text())
    assert report["selected_patients"] == 2 and report["development_patients"] == 1
    assert "pre_split_uncertain_exclusions" not in report
    assert "split_seed" not in report
    assert "not established" in report["prior_data_exposure"]


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "invalid"])
def test_invalid_effort_in_uncertain_reviews_is_not_ignored(real_runner_inputs, value):
    args, base = real_runner_inputs
    path = base / "test_reference_labels.csv"
    labels = pd.read_csv(path, dtype=str)
    labels.loc[2, "review_seconds"] = value
    labels.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Review effort"):
        run_real_experiment.main(args + ["--baseline-only"])


def test_missing_effort_remains_unknown(real_runner_inputs):
    args, base = real_runner_inputs
    path = base / "test_reference_labels.csv"
    labels = pd.read_csv(path, dtype=str)
    labels.loc[0, "review_seconds"] = ""
    labels.to_csv(path, index=False)
    run_real_experiment.main(args + ["--baseline-only"])
    report = json.loads((base / "test_icd_baseline_results.json").read_text())
    assert report["cohort_annotation_effort"]["seconds_total"] is None
    assert report["results"]["icd_baseline"]["reference_review"]["seconds_total"] is None
