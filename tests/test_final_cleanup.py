"""Regression checks for cohort identity handling and command-line entry points."""

import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from prepare_test_cohort import prepare_test_cohort
from src.data_loader import HUMAN_LABEL_COLUMN
from stratified_split import stratified_split


def sampling_files(tmp_path, positive_ids, excluded_ids):
    for name, ids in (("positive", positive_ids), ("negative", ["synthetic-negative"])):
        pd.DataFrame({
            "subject_id": ids,
            "hadm_id": [f"synthetic-admission-{i}" for i in range(len(ids))],
            "text": ["Invented note"] * len(ids),
            "all_icd_codes": ["SYNTH_CODE"] * len(ids),
        }).to_csv(tmp_path / f"{name}.csv", index=False)
    pd.DataFrame({"subject_id": excluded_ids}).to_csv(tmp_path / "exclusions.csv", index=False)
    return tuple(tmp_path / f"{name}.csv" for name in ("positive", "negative", "exclusions"))


@pytest.mark.parametrize("patient_id,excluded_id", [
    (" synthetic-development ", "synthetic-development"),
    ("synthetic-development", " synthetic-development "),
])
def test_sampling_excludes_development_ids_with_surrounding_spaces(tmp_path, patient_id, excluded_id):
    paths = sampling_files(tmp_path, [patient_id], [excluded_id])
    with pytest.raises(ValueError, match="Insufficient eligible"):
        prepare_test_cohort(*paths, size_per_group=1)


def test_sampling_rejects_duplicate_ids_after_normalizing(tmp_path):
    paths = sampling_files(tmp_path, ["synthetic-1", " synthetic-1 "], ["synthetic-development"])
    with pytest.raises(ValueError, match="Duplicate patient"):
        prepare_test_cohort(*paths, size_per_group=1)


def test_sampling_rejects_blank_exclusion_id(tmp_path):
    paths = sampling_files(tmp_path, ["synthetic-1"], [" "])
    with pytest.raises(ValueError, match="Missing development exclusion"):
        prepare_test_cohort(*paths, size_per_group=1)


@pytest.mark.parametrize("ids,error", [
    (["synthetic-1", " synthetic-1 "], "Duplicate patients"),
    (["synthetic-1", " "], "Missing patient identifier"),
    (["synthetic-1", "synthetic-2"], "must be nonempty"),
])
def test_stratified_split_rejects_invalid_cohorts_before_writing(tmp_path, monkeypatch, ids, error):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data" / "processed"
    data.mkdir(parents=True)
    pd.DataFrame({"subject_id": ids, HUMAN_LABEL_COLUMN: [0, 1]}).to_csv(
        data / "merged_hw1.csv", index=False)
    with pytest.raises(ValueError, match=error):
        stratified_split()
    assert not (data / "stratified_test.csv").exists()
    assert not (data / "stratified_development.csv").exists()


@pytest.mark.parametrize("module", ["merge_hw1", "review_patients"])
def test_script_import_does_not_read_write_or_prompt(tmp_path, module):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root)}, input="",
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert not list(tmp_path.iterdir())
