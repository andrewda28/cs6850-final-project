"""Research regressions use invented patients and injected local-model responses."""
import csv
import io
import json
import stat

import numpy as np
import pytest
pytest.importorskip("sklearn", reason="Install requirements-research.txt to test research tools")

from src.llm_client import LLMResponse, LocalClient, LocalConfig
from src.schemas import Patient, Usage
from src.research.artifacts import RunDirectory, read_scores
from src.research.audit import audit_exports
from src.research.inference import LoggedLocalClient, LiveSelected, structured_assessment
from src.research.metrics import binary_metrics, bootstrap_comparison, diagnostic_curves
from src.research.selection import Candidate, FittedCandidate, best_threshold, nested_select


def test_extended_metrics_hand_calculated():
    m = binary_metrics([0, 0, 1, 1], [.1, .6, .4, .9])
    assert m['confusion_matrix'] == [[1, 1], [1, 1]]
    assert m['auroc'] == .75
    assert m['auprc_average_precision'] == pytest.approx(5/6)
    assert m['brier_score'] == pytest.approx(.185)
    assert m['balanced_accuracy'] == m['npv'] == m['ppv'] == .5
    tied = binary_metrics([0, 0, 1, 1], [.5] * 4)
    assert tied['auroc'] == tied['auprc_average_precision'] == .5
    assert binary_metrics([0, 0], [.1, .2])['auroc'] is None
    assert binary_metrics([0, 0], [.1, .2])['auprc_average_precision'] is None


def test_bootstrap_is_paired_and_reproducible():
    args = ([0, 0, 1, 1], {'a': ([.1, .6, .4, .9], [0, 1, 0, 1]),
                             'b': ([.1, .6, .4, .9], [0, 1, 0, 1])})
    result = bootstrap_comparison(*args, repetitions=20, seed=4, reference='a')
    assert result == bootstrap_comparison(*args, repetitions=20, seed=4, reference='a')
    for interval in result['paired_differences']['b'].values():
        assert interval['lower'] == interval['upper'] == 0
    assert result['intervals']['a']['auroc']['undefined_replicates'] > 0


def test_calibration_includes_scores_zero_and_one():
    curve = diagnostic_curves([0, 1, 1], [0, .5, 1], bins=2)
    assert sum(b['n'] for b in curve['calibration']) == 3
    assert curve['calibration'][-1]['n'] == 2
    assert curve['fraction_exactly_half'] == pytest.approx(1/3)


@pytest.mark.parametrize('y,s', [([], []), ([2], [.5]), ([0], [float('nan')]), ([1], [1.1])])
def test_bad_metric_inputs_rejected(y, s):
    with pytest.raises(ValueError):
        binary_metrics(y, s)


def development_inputs():
    y = np.array([0, 1] * 15)
    score = np.linspace(.01, .99, len(y))
    return [f'synthetic-dev-{i}' for i in range(len(y))], ['development'] * len(y), y, {'s': score}, {'s': np.ones(len(y))}


def test_nested_selection_never_scores_its_training_patients(monkeypatch):
    original_fit, original_scores = FittedCandidate.fit, FittedCandidate.scores
    def fit(self, x, y):
        self.training_values = set(x[:, 0])
        return original_fit(self, x, y)
    def score(self, x):
        assert not self.training_values & set(x[:, 0])
        return original_scores(self, x)
    monkeypatch.setattr(FittedCandidate, 'fit', fit)
    monkeypatch.setattr(FittedCandidate, 'scores', score)
    report = nested_select(*development_inputs(), [Candidate('single', 'identity', ('s',))], outer_splits=3, inner_splits=2)
    assert len(report['oof_scores']) == 30
    assert len(report['folds']) == 3
    assert report['nested_oof_mean_calls'] == 1


def test_selection_rejects_test_split_and_duplicate_patients():
    args = list(development_inputs())
    candidates = [Candidate('single', 'identity', ('s',))]
    args[1][0] = 'test_exposed'
    with pytest.raises(ValueError, match='development'):
        nested_select(*args, candidates)
    args = list(development_inputs())
    args[0][0] = args[0][1]
    with pytest.raises(ValueError, match='unique'):
        nested_select(*args, candidates)


@pytest.mark.parametrize('kind', ['identity', 'mean', 'max', 'weighted', 'logistic', 'platt'])
def test_fitted_models_survive_json_freeze(kind):
    x, y = np.array([[.1], [.2], [.8], [.9]]), np.array([0, 0, 1, 1])
    fitted = FittedCandidate(Candidate(kind, kind, ('s',))).fit(x, y)
    restored = FittedCandidate.restore(json.loads(json.dumps(fitted.freeze())))
    assert np.allclose(fitted.scores(x), restored.scores(x))


def test_missing_modality_is_excluded_from_mean_not_zero_filled():
    model = FittedCandidate(Candidate('mean', 'mean', ('a', 'b')))
    assert model.scores(np.array([[.8, np.nan]]))[0] == .8
    with pytest.raises(ValueError, match='No specialist'):
        model.scores(np.array([[np.nan, np.nan]]))


def test_development_threshold_changes_decisions_without_changing_auc():
    y, score = np.array([0, 0, 1, 1]), np.array([.1, .2, .3, .4])
    threshold = best_threshold(y, score)
    assert binary_metrics(y, score, score >= threshold)['balanced_accuracy'] == 1
    assert threshold == pytest.approx(.25)


@pytest.mark.parametrize('kwargs', [{'kind': 'unknown'}, {'features': ()}, {'regularization': -1}, {'fixed_threshold': 2}])
def test_invalid_candidate_rejected(kwargs):
    args = {'name': 'synthetic', 'kind': 'identity', 'features': ('s',), **kwargs}
    with pytest.raises(ValueError):
        Candidate(**args)


def write_scores(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def basic_rows():
    return [dict(patient_id=f'synthetic-{i}', split='development', human_label=str(i), model='s',
                 score=str(.2 + .2*i), predicted_label='1', llm_calls='1', latency_seconds='.1',
                 input_tokens='', output_tokens='4', route='single') for i in range(2)]


def test_saved_decisions_and_unknown_tokens_preserved(tmp_path):
    path = tmp_path / 'scores.csv'
    write_scores(path, basic_rows())
    data = read_scores(path)
    assert data['decisions']['s'].tolist() == [1, 1]
    assert data['costs']['s']['input_tokens_total'] is None
    assert data['costs']['s']['output_tokens_total'] == 8
    assert data['costs']['s']['latency_seconds_per_patient'] == .1


@pytest.mark.parametrize('case', ['duplicate', 'label_conflict', 'split_conflict', 'missing_score', 'missing_model', 'negative_cost'])
def test_invalid_prediction_artifacts_rejected(tmp_path, case):
    rows = basic_rows()
    if case == 'duplicate': rows.append(rows[0].copy())
    if case in {'label_conflict', 'split_conflict', 'missing_model'}:
        row = {**rows[0], 'model': 'other'}
        if case == 'label_conflict': row['human_label'] = '1'
        if case == 'split_conflict': row['split'] = 'test_exposed'
        rows.append(row)
    if case == 'missing_score': rows[0]['score'] = ''
    if case == 'negative_cost': rows[0]['output_tokens'] = '-1'
    path = tmp_path / 'scores.csv'
    write_scores(path, rows)
    with pytest.raises(ValueError): read_scores(path)


def test_partial_run_and_overwrites_rejected(tmp_path):
    store = RunDirectory(tmp_path / 'private-run')
    store.json('status.json', {'status': 'failed'})
    path = store.path / 'scores.csv'
    write_scores(path, basic_rows())
    with pytest.raises(ValueError, match='Incomplete'): read_scores(path)
    with pytest.raises(FileExistsError): store.json('status.json', {})
    with pytest.raises(FileExistsError): RunDirectory(store.path)
    assert stat.S_IMODE((store.path / 'status.json').stat().st_mode) == 0o600


class FakeOpener:
    def __init__(self, content): self.content = content
    def open(self, request, timeout):
        self.request = request
        return io.BytesIO(json.dumps({'choices': [{'message': {'content': self.content}, 'finish_reason': 'stop'}],
                                     'usage': {'prompt_tokens': 10, 'completion_tokens': 5}}).encode())


def test_raw_response_survives_parse_failure_without_default_score(tmp_path):
    client = LoggedLocalClient(LocalConfig('synthetic', approved=True), tmp_path / 'calls.jsonl')
    client._opener = FakeOpener('malformed synthetic response')
    with pytest.raises(RuntimeError): client.score(Patient('synthetic-id', clinical_text='invented'), 'test')
    client.close()
    record = json.loads((tmp_path / 'calls.jsonl').read_text())
    assert record['status'] == 'failed'
    assert record['request_attempted'] is True
    assert 'malformed synthetic response' in record['raw_response']
    assert 'score' not in record
    assert 'synthetic-id' not in json.dumps(record['request'])


def test_structured_quotes_must_come_from_evidence(tmp_path):
    client = LoggedLocalClient(LocalConfig('synthetic', approved=True), tmp_path / 'calls.jsonl')
    content = {'score': .1, 'status': 'no_support', 'supporting_quotes': ['invented absent quote'],
               'opposing_quotes': [], 'limitations': 'Synthetic'}
    client._opener = FakeOpener(json.dumps(content))
    with pytest.raises(RuntimeError, match='structured'):
        structured_assessment(client, Patient('synthetic-id', clinical_text='different invented note'))
    client.close()


def test_live_adaptive_executes_only_routed_specialists():
    class Scripted:
        def __init__(self, initial): self.initial, self.calls = initial, 0
        def score(self, patient, role):
            self.calls += 1
            self.last_content = {'status': 'insufficient', 'supporting_quotes': [],
                                 'opposing_quotes': [], 'limitations': 'Synthetic'}
            return LLMResponse(self.initial if self.calls == 1 else .8, Usage(10, 5, 1))
    fitted = FittedCandidate(Candidate('adaptive', 'adaptive', ('single_candidate', 'notes'), band=(.4, .6)))
    patient = Patient('synthetic-id', clinical_text='Invented note')
    cheap = Scripted(.1)
    result = LiveSelected(fitted, cheap, cheap).predict(patient)
    assert result.usage.llm_calls == cheap.calls == 1
    assert result.route == 'single_only'
    ambiguous = Scripted(.5)
    result = LiveSelected(fitted, ambiguous, ambiguous).predict(patient)
    assert result.usage.llm_calls == ambiguous.calls == 2
    assert result.route == 'single_to_multi'
    assert result.score == .8


def test_capture_manifest_requires_completion_and_all_patients(tmp_path):
    path = tmp_path / 'scores.csv'
    write_scores(path, basic_rows())
    (tmp_path/'manifest.json').write_text(json.dumps({'evaluated_patients': 3}))
    with pytest.raises(ValueError, match='completion marker'): read_scores(path)
    (tmp_path/'status.json').write_text('{"status":"complete"}')
    with pytest.raises(ValueError, match='Patient count'): read_scores(path)


def test_missing_only_fallback_uses_training_prevalence():
    model = FittedCandidate(Candidate('mean', 'mean', ('s',))).fit(
        np.array([[.1],[.2],[.3],[.9]]), np.array([0,0,0,1]))
    assert model.scores(np.array([[np.nan]]))[0] == .25
    assert model.freeze()['training_prevalence'] == .25


@pytest.mark.parametrize('usage', [[], False, ''])
def test_malformed_usage_never_becomes_unknown(usage):
    class Opener:
        def open(self, request, timeout):
            return io.BytesIO(json.dumps({'choices':[{'message':{'content':'{"score":0.5}'}}], 'usage':usage}).encode())
    client = LocalClient(LocalConfig('synthetic', approved=True))
    client._opener = Opener()
    with pytest.raises(RuntimeError): client.score(Patient('synthetic'), 'test')
