"""Clipped probabilities can coincide while the decisions differ."""
from types import SimpleNamespace
import numpy as np
import pytest

from experiments import inference_benchmark_worker as benchmark
from experiments import prepared_inference_worker as prepared
from experiments.output_calibration_core import labels_from_raw
from experiments.shared_leaf_basis import probabilities


def source_and_candidate(task):
    if task == 'multiclass':
        raw = np.array([[0., -20., -21.]])
        shifts = np.array([8., -10., -10.])
        other = np.array([[0., -17., -21.]])
        expected = [0]
    else:
        raw = np.array([[20., -20.]])
        shifts = raw[0]
        other = np.array([[19., -21.]])
        expected = [[True, True]]
    np.testing.assert_array_equal(probabilities(raw, task), probabilities(other, task))
    source = SimpleNamespace(base=SimpleNamespace(task=task), decision_shifts=shifts,
        predict=lambda x: probabilities(raw, task),
        predict_labels=lambda x: labels_from_raw(raw, task, shifts))
    candidate = SimpleNamespace(predict=lambda x: probabilities(other, task),
        predict_labels=lambda x: labels_from_raw(other, task, shifts),
        raw_device=lambda x: SimpleNamespace(get=lambda: other))
    np.testing.assert_array_equal(source.predict_labels(None), expected)
    return source, candidate


@pytest.mark.parametrize('task, count', [('multiclass', 1), ('multilabel', 2)])
def test_device_raw_decisions_and_cpu_oracle(task, count):
    source, candidate = source_and_candidate(task)
    x = np.zeros((1, 1))
    assert benchmark.decision_disagreements(source, source, x) == 0
    assert benchmark.decision_disagreements(candidate, source, x, x) == count


@pytest.mark.parametrize('worker', [benchmark, prepared])
@pytest.mark.parametrize('task', ['multiclass', 'multilabel'])
def test_workers_reject_invisible_disagreement(monkeypatch, worker, task):
    source, candidate = source_and_candidate(task)
    monkeypatch.setattr(worker, 'load_inputs', lambda job: np.zeros((1, 1)))
    monkeypatch.setattr(worker, 'ROLES', ('test',))
    monkeypatch.setattr(worker, 'batch_sizes', lambda n: [n])
    monkeypatch.setattr(worker.ThresholdModel, 'load', lambda path: source)
    monkeypatch.setattr(prepared, 'prepare_measured', lambda *args: (candidate, {}))
    job = dict(backend='cpu', models={'test': {'path': 'stub'}}, paths=['prepared'])
    if worker is benchmark:
        # Force the CPU reference check to use a different second decision.
        decisions = iter([candidate.predict_labels(None), source.predict_labels(None)])
        source.predict_labels = lambda x: next(decisions)
    with pytest.raises(RuntimeError, match='calibrated decisions'):
        worker.timing(job)
