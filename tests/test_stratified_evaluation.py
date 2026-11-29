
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
