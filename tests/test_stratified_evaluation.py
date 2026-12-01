
import pandas as pd

from stratified_split import stratified_split
from src.data_loader import HUMAN_LABEL_COLUMN


def test_stratified_split(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)

    df = pd.DataFrame({
        "subject_id": [str(i) for i in range(287)],
        HUMAN_LABEL_COLUMN: (
            [1] * 161 + [0] * 93 + [-1] * 33
        )
    })

    df.to_csv(
        data_dir / "merged_hw1.csv",
        index=False
    )

    development, test = stratified_split()

    assert len(development) == 203
    assert len(test) == 51

    assert not (
        set(development["subject_id"])
        & set(test["subject_id"])
    )

    assert development[HUMAN_LABEL_COLUMN].isin([0, 1]).all()
    assert test[HUMAN_LABEL_COLUMN].isin([0, 1]).all()

    assert (development[HUMAN_LABEL_COLUMN] == 1).sum() == 129
    assert (development[HUMAN_LABEL_COLUMN] == 0).sum() == 74

    assert (test[HUMAN_LABEL_COLUMN] == 1).sum() == 32
    assert (test[HUMAN_LABEL_COLUMN] == 0).sum() == 19

    _, repeated_test = stratified_split()

    assert set(test["subject_id"]) == set(
        repeated_test["subject_id"]
    )

    assert (data_dir / "stratified_development.csv").exists()
    assert (data_dir / "stratified_test.csv").exists()


def test_stratified_evaluation_loader(tmp_path, monkeypatch):

    import gzip

    from run_real_experiment import load_stratified_patients

    monkeypatch.chdir(tmp_path)

    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)

    df = pd.DataFrame({
        "subject_id": [str(i + 1) for i in range(287)],
        "hadm_id": [str(i + 1000) for i in range(287)],
        "text": ["Synthetic clinical note"] * 287,
        "all_icd_codes": (
            ["G300"] * 161 + ["4019"] * 126
        ),
        HUMAN_LABEL_COLUMN: (
            [1] * 161 + [0] * 93 + [-1] * 33
        )
    })

    df.to_csv(
        data_dir / "merged_hw1.csv",
        index=False
    )

    development, test = stratified_split()

    diagnosis_file = tmp_path / "diagnoses_icd.csv.gz"

    diagnoses = pd.DataFrame({
        "subject_id": df["subject_id"],
        "hadm_id": df["hadm_id"],
        "seq_num": [1] * 287,
        "icd_code": df["all_icd_codes"],
        "icd_version": [10] * 161 + [9] * 126
    })

    with gzip.open(
        diagnosis_file,
        "wt",
        encoding="utf-8"
    ) as f:
        diagnoses.to_csv(f, index=False)

    patients, references = load_stratified_patients(
        diagnosis_file
    )

    assert len(patients) == 51
    assert len(references) == 51

    patient_ids = {p.patient_id for p in patients}
    reference_ids = {r.patient_id for r in references}

    assert patient_ids == reference_ids
    assert patient_ids == set(test["subject_id"])

    assert not (
        patient_ids & set(development["subject_id"])
    )

    assert sum(r.label == 1 for r in references) == 32
    assert sum(r.label == 0 for r in references) == 19

    assert all(p.diagnoses for p in patients)

    expected_labels = dict(zip(
        test["subject_id"],
        test[HUMAN_LABEL_COLUMN]
    ))

    for reference in references:
        assert reference.label == expected_labels[
            reference.patient_id
        ]


def test_frozen_runner_with_injected_local_responses(tmp_path, monkeypatch, capsys):
    import csv
    import io
    import json
    import stat
    import sys

    from openpyxl import Workbook
    import run_real_experiment as runner

    cohort_dir = tmp_path / "cohorts"
    cohort_dir.mkdir()
    test = pd.DataFrame({
        "subject_id": [f"synthetic-{i}" for i in range(51)],
        "hadm_id": [f"admission-{i}" for i in range(51)],
        "text": ["Invented export evidence"] * 51,
        "all_icd_codes": ["SYNTH_POS"] * 32 + ["SYNTH_NEG"] * 19,
        HUMAN_LABEL_COLUMN: [1] * 32 + [0] * 19,
    })
    test.to_csv(cohort_dir / "stratified_test.csv", index=False)
    pd.DataFrame({
        "subject_id": [f"development-{i}" for i in range(203)],
        HUMAN_LABEL_COLUMN: [0] * 203,
    }).to_csv(cohort_dir / "stratified_development.csv", index=False)
    diagnoses = tmp_path / "diagnoses.csv"
    test[["subject_id", "hadm_id"]].assign(
        icd_version="10", icd_code=test["all_icd_codes"],
    ).to_csv(diagnoses, index=False)
    dictionary = tmp_path / "dictionary.csv"
    dictionary.write_text("icd_code,icd_version\nSYNTH_POS,10\nSYNTH_NEG,10\n")
    excel = tmp_path / "definitions.xlsx"
    workbook = Workbook()
    workbook.active.title = "adrd_sd_ccw"
    workbook.active.append(["dx code", "code type", "Notes"])
    workbook.active.append(["SYNTH_POS", "ICD10", "synthetic"])
    workbook.save(excel)
    common_args = [
        "run_real_experiment.py", "--stratified", "--cohort-dir", str(cohort_dir),
        "--diagnoses", str(diagnoses), "--dictionary", str(dictionary), "--excel", str(excel),
    ]

    baseline = tmp_path / "baseline.json"
    monkeypatch.setattr(sys, "argv", common_args + ["--baseline-only", "--output", str(baseline)])
    runner.main()
    report = json.loads(baseline.read_text())
    assert set(report["results"]) == {"icd_baseline"}
    assert report["results"]["icd_baseline"]["metrics"]["accuracy"] == 1
    assert report["modality_coverage"] is None

    calls = []

    class SyntheticOpener:
        def open(self, request, timeout):
            payload = json.loads(request.data)
            assert request.full_url == "http://127.0.0.1:8000/v1/chat/completions"
            assert HUMAN_LABEL_COLUMN not in request.data.decode()
            assert "synthetic-0" not in request.data.decode()
            calls.append(payload)
            content = '{"score": 0.5}'
            return io.BytesIO(json.dumps({
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }).encode())

    actual_client = runner.LocalClient

    def local_client(config):
        client = actual_client(config)
        client._opener = SyntheticOpener()
        return client

    monkeypatch.setattr(runner, "LocalClient", local_client)
    full = tmp_path / "full.json"
    export = tmp_path / "grading.csv"
    notes = tmp_path / "notes.csv.gz"
    test[["subject_id", "hadm_id"]].assign(
        note_id=[f"note-{i}" for i in range(51)], charttime="01", text="Invented source evidence",
    ).to_csv(notes, index=False)
    notes_frame = pd.read_csv(notes)
    notes_frame.loc[0, "text"] += "\n\n" + "x" * 40000 + "\n\nInvented ending"
    notes_frame.to_csv(notes, index=False)
    preflight_args = common_args + [
        "--notes", str(notes), "--local-model", "synthetic-model", "--approved-local",
        "--context-tokens", "32768", "--evidence-policy", "bounded",
    ]
    monkeypatch.setattr(sys, "argv", preflight_args + ["--context-preflight"])
    runner.main()
    printed = capsys.readouterr().out
    assert '"distinct_patients_over_budget": 1' in printed
    assert '"distinct_patients_over_budget": 0' in printed
    assert "Invented source evidence" not in printed
    assert "synthetic-0" not in printed
    assert calls == []
    monkeypatch.setattr(sys, "argv", common_args + [
        "--output", str(full), "--prediction-export", str(export), "--notes", str(notes),
        "--local-model", "synthetic-model", "--approved-local", "--context-tokens", "32768",
        "--evidence-policy", "bounded",
    ])
    runner.main()
    report = json.loads(full.read_text())
    assert report["evaluated_patients"] == 51
    assert report["evidence_policy"]["patients_changed"] == 1
    def note_text(index):
        return json.loads(calls[index]["messages"][1]["content"])["clinical_text"]

    assert note_text(1) == note_text(103)
    assert note_text(52) == note_text(104) == note_text(1).removeprefix("CLINICAL NOTES:\n")
    assert "Invented ending" in note_text(52)
    assert "x" * 40000 not in note_text(52)
    assert report["modality_coverage"]["clinical_text"]["patients_with_evidence"] == 51
    assert report["modality_coverage"]["procedure_text"]["source"] == "unavailable"
    assert set(report["results"]) == {"icd_baseline", "single_llm", "multi_agent", "adaptive_agent"}
    adaptive = report["results"]["adaptive_agent"]
    assert adaptive["escalation"] == {"count": 51, "fraction": 1}
    assert adaptive["costs"]["input_tokens"] == 1020
    assert adaptive["costs"]["output_tokens"] == 204
    assert adaptive["costs"]["llm_calls"] == 102
    assert len(calls) == 205
    assert any("Invented source evidence" in str(call) for call in calls)
    assert all("Invented export evidence" not in str(call) for call in calls)
    assert "Invented source evidence" not in full.read_text()
    assert "synthetic-0" not in capsys.readouterr().out
    assert stat.S_IMODE(export.stat().st_mode) == 0o600
    with export.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 51
    assert rows[0]["human_label"] == rows[0]["icd_baseline"] == "1"

    class FailingOpener(SyntheticOpener):
        def open(self, request, timeout):
            if b"Invented source evidence" in request.data:
                raise OSError("synthetic-private-failure")
            return super().open(request, timeout)

    def failing_client(config):
        client = actual_client(config)
        client._opener = FailingOpener()
        return client

    import pytest

    failed = tmp_path / "failed.json"
    monkeypatch.setattr(runner, "LocalClient", failing_client)
    monkeypatch.setattr(sys, "argv", common_args + [
        "--output", str(failed), "--notes", str(notes), "--local-model", "synthetic-model",
        "--approved-local", "--context-tokens", "32768", "--evidence-policy", "bounded",
    ])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 1
    assert not failed.exists()
    terminal = capsys.readouterr()
    assert "single_llm failed at case 1/51" in terminal.err
    assert "synthetic-private-failure" not in terminal.err
