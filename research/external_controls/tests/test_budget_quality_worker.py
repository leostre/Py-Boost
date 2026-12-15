"""H-QB1 must replay and evaluate exactly the record sealed for this job."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

import budget_quality_worker as qb


@pytest.fixture
def job(tmp_path):
    artifact = tmp_path / 'model'
    artifact.write_text('0.9')
    development = tmp_path / 'development.npz'
    np.savez(development, selection=[[0.9, 0.1]])
    model = dict(identity='d3-t40', artifact=str(artifact), sha256=qb.digest(artifact),
                 development_file=str(development), development_sha256=qb.digest(development))
    record = dict(case_id='X_1', family='pyboost', models=[model], test_evaluated=False)
    directory = tmp_path / 'test' / 'X_1' / 'pyboost'
    directory.mkdir(parents=True)
    return record, directory


def seal(tmp_path, records):
    path = tmp_path / 'pretest_choices.json'
    choice = dict(case_id='X_1', family='pyboost', chosen=dict(model_id='d3-t40'))
    qb.write(path, dict(status='choices_sealed_before_test', records=records, choices=[choice]))
    ref = dict(path=path, sha256=qb.digest(path))
    qb.write(tmp_path / 'whole_cohort_audit.json',
             dict(status='passed', pretest_seal_sha256=ref['sha256']))
    return ref


@pytest.mark.parametrize('standard_directory', [True, False])
def test_replay_and_test_use_the_unique_sealed_pair(job, tmp_path, monkeypatch, standard_directory):
    record, directory = job
    if not standard_directory:
        directory = tmp_path
    ref = seal(tmp_path, [dict(record, family='catboost'), dict(record, case_id='X_2'), record])

    def load_case(cfg, case_id, include_test=False):
        assert case_id == 'X_1'
        role = 'test' if include_test else 'selection'
        return dict(outputs=2), {}, {role: [7]}, {role: (np.zeros((1, 1)), np.array([0]))}

    monkeypatch.setattr(qb, 'load_case', load_case)
    monkeypatch.setattr(qb, 'guard', lambda cfg: None)
    monkeypatch.setattr(qb, 'native_load', lambda path: float(Path(path).read_text()))
    monkeypatch.setattr(qb, 'native_raw', lambda p, x: np.array([[p, 1 - p]]))
    qb.test_worker({}, record, directory, ref, audit_only=True)
    replay = json.loads((directory / 'pretest_replay.json').read_bytes())
    assert [row['identity'] for row in replay['audit']] == ['d3-t40']
    assert not (directory / 'test.json').exists()
    qb.test_worker({}, record, directory, ref)
    with np.load(directory / 'd3-t40-test.npz') as predictions:
        np.testing.assert_allclose(predictions['raw'], [[0.9, 0.1]])


def unexpected_load(*args, **kwargs):
    pytest.fail('unverified record reached data loading')


def test_reject_modified_pretest_file(job, tmp_path, monkeypatch):
    record, directory = job
    ref = seal(tmp_path, [record])
    path = ref['path']
    path.write_bytes(path.read_bytes() + b' ')
    monkeypatch.setattr(qb, 'load_case', unexpected_load)
    with pytest.raises(RuntimeError, match='changed'):
        qb.test_worker({}, record, directory, ref, audit_only=True)


def test_parse_only_the_verified_bytes(job, tmp_path, monkeypatch):
    import verified_input

    record, directory = job
    ref = seal(tmp_path, [])
    original = verified_input.verified_bytes

    def replace_after_verification(path, expected):
        data = original(path, expected)
        seal(tmp_path, [record])
        return data

    monkeypatch.setattr(verified_input, 'verified_bytes', replace_after_verification)
    monkeypatch.setattr(qb, 'load_case', unexpected_load)
    with pytest.raises(RuntimeError, match='record'):
        qb.test_worker({}, record, directory, ref, audit_only=True)
    assert qb.digest(ref['path']) != ref['sha256']


@pytest.mark.parametrize('audit_only', [True, False])
@pytest.mark.parametrize('change', ['artifact', 'metadata', 'missing', 'duplicate', 'other_job'])
def test_reject_unbound_record_before_loading_data(job, tmp_path, monkeypatch, change, audit_only):
    record, directory = job
    other = dict(record, case_id='X_2')
    records = [other, record]
    if change == 'missing':
        records.remove(record)
    elif change == 'duplicate':
        records.append(record)
    ref = seal(tmp_path, records)
    if change == 'artifact':
        replacement = tmp_path / 'replacement'
        replacement.write_text('0.2')
        record['models'][0].update(artifact=str(replacement), sha256=qb.digest(replacement))
    elif change == 'metadata':
        record['test_evaluated'] = True
    elif change == 'other_job':
        record = other
    monkeypatch.setattr(qb, 'load_case', unexpected_load)
    with pytest.raises(RuntimeError, match='record'):
        qb.test_worker({}, record, directory, ref, audit_only)
    assert not list(directory.iterdir())


@pytest.mark.parametrize('audit_only', [True, False])
@pytest.mark.parametrize('source', ['arguments', 'development'])
@pytest.mark.parametrize('substitution', [dict(case_id='X_2'), dict(family='catboost')])
def test_cli_rejects_another_sealed_job(job, tmp_path, monkeypatch, substitution, source, audit_only):
    record, _ = job
    other = dict(record, **substitution)
    ref = seal(tmp_path, [record, other])
    config = tmp_path / 'config.json'
    parent = tmp_path / 'development' / 'X_1' / 'pyboost' if source == 'development' else tmp_path
    path = parent / 'record.json'
    qb.write(config, {})
    qb.write(path, other)
    args = ['worker', str(config), str(tmp_path / 'output'),
            '--test-record', str(path), '--seal', str(ref['path']), '--seal-sha', ref['sha256']]
    if source == 'arguments':
        args.extend(['--case', 'X_1', '--family', 'pyboost'])
    if audit_only:
        args.append('--audit-only')
    monkeypatch.setattr(sys, 'argv', args)
    monkeypatch.setattr(qb, 'load_case', unexpected_load)
    with pytest.raises(RuntimeError, match='record'):
        qb.main()


def test_summary_rejects_replaced_choices_even_when_no_predictions_remain(job, tmp_path):
    record, directory = job
    ref = seal(tmp_path, [record])
    qb.write(tmp_path / 'development_manifest.json', dict(records=[record]))
    qb.write(directory / 'test.json', dict(pretest_seal_sha256=ref['sha256'], predictions={}))
    pins = {}
    qb.record_manifest(pins, directory, record, ref['sha256'])
    # An empty selection would otherwise bypass all prediction reads.
    qb.write(ref['path'], dict(choices=[]))
    cfg = dict(quality_cases=['X_1'], depths=[], prefixes=[])
    with pytest.raises(RuntimeError, match='seal'):
        qb.summarize(cfg, [record], tmp_path, pins)
    assert not (tmp_path / 'report.json').exists()
