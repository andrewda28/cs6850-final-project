"""Exercise the complete research CLI with synthetic exports and fake inference."""

import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
pytest.importorskip("sklearn", reason="Install requirements-research.txt to test research tools")
from openpyxl import Workbook

import run_research
import run_research_inference
from src.data_loader import HUMAN_LABEL_COLUMN
from src.evaluate_cohort import annotation_effort
from src.research.artifacts import read_scores
from src.research.metrics import binary_metrics


def test_source_archive_metadata_does_not_require_git(tmp_path, monkeypatch):
    monkeypatch.setattr(run_research, "__file__", str(tmp_path / "run_research.py"))
    report = run_research.metadata()
    assert report["commit"] is None
    assert report["working_tree_dirty"] is None
    assert report["packages"]["scikit-learn"]


def test_source_archive_metadata_does_not_claim_parent_repository(tmp_path, monkeypatch):
    monkeypatch.setattr(run_research, "__file__", str(tmp_path / "run_research.py"))
    from subprocess import CompletedProcess
    monkeypatch.setattr(run_research.subprocess, "run", lambda *a, **k:
                        CompletedProcess(a[0], 0, str(tmp_path.parent) + "\n", ""))
    assert run_research.metadata()["commit"] is None


def test_research_inference_selection_and_test_evaluation(tmp_path, monkeypatch):
    dev, test = tmp_path / 'dev.csv', tmp_path / 'test.csv'
    frames = []
    for path, prefix, n in [(dev, 'development', 16), (test, 'heldout', 8)]:
        frame = pd.DataFrame({
            'subject_id': [f'synthetic-{prefix}-{i}' for i in range(n)],
            'hadm_id': [f'synthetic-{prefix}-admission-{i}' for i in range(n)],
            'text': [f'Invented fixture {i}; no actual clinical source.' for i in range(n)],
            'all_icd_codes': ['SYNTH_POS' if i % 2 else 'SYNTH_NEG' for i in range(n)],
            HUMAN_LABEL_COLUMN: [i % 2 for i in range(n)],
        })
        frame.to_csv(path, index=False)
        frames.append(frame)
    diagnoses = tmp_path / 'diagnoses.csv'
    pd.concat(frames)[['subject_id','hadm_id','all_icd_codes']].rename(
        columns={'all_icd_codes': 'icd_code'}).assign(icd_version=10).to_csv(diagnoses,index=False)
    dictionary = tmp_path / 'dictionary.csv'
    dictionary.write_text('icd_code,icd_version\nSYNTH_POS,10\nSYNTH_NEG,10\n')
    excel = tmp_path / 'definitions.xlsx'
    workbook = Workbook()
    workbook.active.title = 'adrd_sd_ccw'
    workbook.active.append(['dx code','code type','Notes'])
    workbook.active.append(['SYNTH_POS','ICD10','synthetic fixture'])
    workbook.save(excel)

    class Opener:
        def open(self, request, timeout):
            payload = json.loads(request.data)
            assert HUMAN_LABEL_COLUMN not in request.data.decode()
            assert 'synthetic-development-' not in request.data.decode()
            user = json.loads(payload['messages'][1]['content'])
            score = .8 if any(d['code']=='SYNTH_POS' for d in user['diagnoses']) else .2
            content = {'score': score, 'status': 'insufficient', 'supporting_quotes': [],
                       'opposing_quotes': [], 'limitations': 'Synthetic test only'}
            return io.BytesIO(json.dumps({'choices': [{'message': {'content': json.dumps(content)}, 'finish_reason':'stop'}],
                                         'usage': {'prompt_tokens': 20, 'completion_tokens': 10}}).encode())
    actual = run_research_inference.LoggedLocalClient
    def client(config, path):
        result = actual(config, path)
        result._opener = Opener()
        return result
    monkeypatch.setattr(run_research_inference, 'LoggedLocalClient', client)
    common = ['--diagnoses', str(diagnoses), '--dictionary', str(dictionary), '--excel', str(excel),
              '--local-model','synthetic-model','--model-revision','synthetic-revision',
              '--context-tokens','32768','--approved-local']
    dev_run = tmp_path / 'dev-run'
    run_research_inference.main(common + ['--cohort',str(dev),'--split','development','--output',str(dev_run)])
    data = read_scores(dev_run / 'scores.csv')
    assert len(data['patient_ids']) == 16
    assert np.isnan(data['scores']['procedure']).all()
    assert data['calls']['procedure'].sum() == 0
    assert 'original_notes' in data['scores']
    candidates = tmp_path / 'candidates.json'
    from src.research.candidates import candidate_pool
    candidates.write_text(json.dumps(candidate_pool('all')))
    selected = tmp_path / 'selection'
    run_research.main(['select','--scores',str(dev_run/'scores.csv'),'--candidates',str(candidates),
                      '--outer-folds','2','--inner-folds','2','--output',str(selected)])
    frozen = selected / 'frozen_selection.json'
    test_run = tmp_path / 'test-run'
    run_research_inference.main(common + ['--cohort',str(test),'--split','test_exposed',
        '--development',str(dev),'--frozen',str(frozen),'--output',str(test_run)])
    result_dir = tmp_path / 'evaluation'
    run_research.main(['evaluate','--scores',str(test_run/'scores.csv'),'--frozen',str(frozen),
                      '--bootstrap','10','--output',str(result_dir)])
    report = json.loads((result_dir/'evaluation.json').read_text())
    assert report['inference_protocol_verified'] is True
    assert report['selected_primary_result'] == 'selected_live'
    assert report['test_status'] == 'test_exposed'
    assert report['measured_costs']['selected_live']['llm_calls'] >= 8
    saved = pd.read_csv(result_dir/'aligned_predictions.csv')
    for model, group in saved.groupby('model'):
        actual_metrics = binary_metrics(group.human_label, group.score, group.predicted_label)
        assert actual_metrics == report['metrics'][model]
    assert (result_dir/'roc.pdf').exists()
    assert (result_dir/'calibration.png').exists()
    assert (selected/'development_cost_tradeoff.png').exists()
    # The same test patients may never be reclassified as development by selection.
    with pytest.raises(ValueError, match='development'):
        run_research.main(['select','--scores',str(test_run/'scores.csv'),'--candidates',str(candidates),
                          '--output',str(tmp_path/'invalid-selection')])
    # Reject changing the inference protocol after freezing, before writing a run.
    changed = [value if value != 'synthetic-revision' else 'different-revision' for value in common]
    with pytest.raises(ValueError, match='protocol differs'):
        run_research_inference.main(changed + ['--cohort',str(test),'--split','test_exposed',
            '--development',str(dev),'--frozen',str(frozen),'--output',str(tmp_path/'invalid-run')])
    assert not (tmp_path/'invalid-run').exists()


def test_uncertain_review_effort_is_counted_and_validated(tmp_path):
    path = tmp_path / 'test_reference_labels.csv'
    path.write_text('human_label,review_seconds\n1,10\n-1,20\n')
    assert annotation_effort(tmp_path)['seconds_total'] == 30
    path.write_text('human_label,review_seconds\n1,10\n-1,-20\n')
    with pytest.raises(ValueError): annotation_effort(tmp_path)
