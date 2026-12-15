import ast
from pathlib import Path
import json
import signal
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import external_quality_core
from experiments.model_bank_core import traffic_schedule,latency_summary


def test_same_causal_request_plan_covers_all_five_real_tasks():
    for kind in ('uniform','skew'):
        a=traffic_schedule(5,128,kind,20261021)
        assert len(a)==128 and a[:5]==list(range(5)) and set(a)==set(range(5))
        assert a==traffic_schedule(5,128,kind,20261021)
    assert latency_summary([1,2,3])['requests']==3


def test_shared_loader_does_not_silently_replace_auto_by_one_estimator():
    path=Path(__file__).resolve().parents[1]/'tfm_bank_worker.py'
    source=ast.parse(path.read_text(encoding='utf-8'))
    function=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='shared_spec')
    calls=[n for n in ast.walk(function) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='initialize_tabpfn_model']
    assert len(calls)==1
    assert 'n_estimators_override' not in {k.arg for k in calls[0].keywords}


def test_isolation_reference_is_paired_same_batch_not_different_full_batch():
    path=Path(__file__).resolve().parents[1]/'tfm_bank_worker.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    comparisons=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='allclose']
    assert len(comparisons)==1
    assert [ast.unparse(a) for a in comparisons[0].args[:2]]==['actual','before']


@pytest.mark.parametrize('failure', ['launch', 'error', 'timeout', 'missing', 'foreign', 'wrong_mode', 'running'])
def test_retry_cannot_inherit_timings(tmp_path, monkeypatch, failure):
    if sys.platform == 'win32':
        monkeypatch.setitem(sys.modules, 'resource', SimpleNamespace())
    import tfm_bank_worker as worker

    config = tmp_path/'input.json'
    config.write_text(json.dumps(dict(worker_timeout_seconds=60, bank_requests=32)))
    out = tmp_path/'out'
    mode, family = 'fit_with_cache', 'tabpfn_auto'
    monkeypatch.setattr(sys, 'argv', ['tfm_bank_worker', str(config), str(out)])
    monkeypatch.setattr(worker, 'worker_plan', lambda: [(mode, family)])
    monkeypatch.setattr(worker.subprocess, 'run', lambda *a, **kw: None)
    monkeypatch.setattr(worker.os, 'killpg', lambda *_: None, raising=False)
    monkeypatch.setattr(signal, 'SIGKILL', 9, raising=False)
    paths = []

    def launch(command, **kwargs):
        path = Path(command[3])
        paths.append(path)
        token = command[command.index('--attempt-id') + 1]
        payload = dict(mode=mode, family=family, status='complete', attempt_id=token,
                       metrics=[dict(p95_ms=8)], config_sha256=worker.digest(config))
        if len(paths) == 1:
            worker.write(path, payload)
        elif failure == 'launch':
            raise OSError('failed to launch')
        elif failure == 'foreign':
            worker.write(path, dict(payload, attempt_id='unrelated'))
        elif failure == 'wrong_mode':
            worker.write(path, dict(payload, mode='other'))
        elif failure == 'running':
            worker.write(path, dict(payload, status='running'))

        def wait(timeout):
            if len(paths) == 2 and timeout == 60:
                if failure == 'timeout':
                    raise subprocess.TimeoutExpired(command, timeout)
                if failure == 'error':
                    return 1
            return 0
        return SimpleNamespace(wait=wait, pid=1)

    monkeypatch.setattr(worker.subprocess, 'Popen', launch)
    worker.main()
    previous = paths[0].read_bytes()
    assert json.loads(previous)['metrics'] == [dict(p95_ms=8)]
    worker.main()
    report = json.loads((out/'report.json').read_text())
    failed = report['workers'][0]
    assert not failed.get('metrics')
    assert report['status'] == 'partial'
    assert failed['status'] == ('timeout' if failure == 'timeout' else 'worker_failed')
    assert failed['attempt_id'] and failed['attempt_id'] != json.loads(previous)['attempt_id']
    assert paths[1].parent != paths[0].parent
    assert paths[0].read_bytes() == previous


def test_first_checkpoint_identifies_child_before_loading_model(tmp_path, monkeypatch):
    if sys.platform == 'win32':
        monkeypatch.setitem(sys.modules, 'resource', SimpleNamespace())
    import tfm_bank_worker as worker

    config, output = tmp_path/'config.json', tmp_path/'worker.json'
    manifest = tmp_path/'manifest.json'
    manifest.write_text('{}')
    weights = tmp_path/'weights'/'v'/'model'
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b'test')
    cfg = dict(quality_development_manifest=str(manifest), quality_development_sha256=worker.digest(manifest),
               environment_root=str(tmp_path), weights_revision='v', weights_filename='model',
               weights_sha256=worker.digest(weights), torch_memory_fraction=.4, quality_cases=['sample'])
    config.write_text(json.dumps(cfg))
    monkeypatch.setattr(sys, 'argv', ['tfm_bank_worker', str(config), str(output), '--mode', 'fit_with_cache',
                                      '--family', 'tabpfn_auto', '--attempt-id', 'current'])
    cuda = SimpleNamespace(set_per_process_memory_fraction=lambda value: None)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda, set_num_threads=lambda n: None,
                                                             OutOfMemoryError=MemoryError))
    monkeypatch.setitem(sys.modules, 'tabpfn', SimpleNamespace(TabPFNClassifier=None))
    monkeypatch.setattr(worker, 'gpu_guard', lambda cfg: 10)
    monkeypatch.setattr(worker, 'gpu_processes', dict)

    def stop(weights, torch):
        saved = json.loads(output.read_text())
        assert saved['attempt_id'] == 'current' and saved['config_sha256'] == worker.digest(config)
        raise RuntimeError('stop before loading')

    monkeypatch.setattr(worker, 'shared_spec', stop)
    with pytest.raises(RuntimeError, match='stop before loading'):
        worker.main()
    assert json.loads(output.read_text())['error'] == 'stop before loading'


@pytest.mark.parametrize('loads', [(20, 70), (70, 20)])
def test_profile_cuda_counters_exclude_warmup_and_previous_requests(monkeypatch, loads):
    if sys.platform == 'win32':
        monkeypatch.setitem(sys.modules, 'resource', SimpleNamespace())
    import tfm_bank_worker as worker

    class Cuda:
        peak = 100

        def reset_peak_memory_stats(self):
            self.peak = 10  # resident state survives a statistics reset

        def max_memory_allocated(self):
            return self.peak

        def max_memory_reserved(self):
            return self.peak + 3

    cuda = Cuda()
    observed = []
    for load in loads:
        with worker.profile_peaks(cuda) as peaks:
            cuda.peak = max(cuda.peak, load)
        observed.append((peaks['cuda_peak_allocated_bytes'], peaks['cuda_peak_reserved_bytes']))
    assert observed == [(load, load + 3) for load in loads]


@pytest.mark.parametrize('changed', ['features', 'split'])
def test_tfm_reread_rejects_replaced_input(tmp_path, monkeypatch, changed):
    if sys.platform == 'win32':
        monkeypatch.setitem(sys.modules, 'resource', SimpleNamespace())
    import tfm_bank_worker as worker

    data, split = tmp_path / 'data.npz', tmp_path / 'split.npz'
    np.savez(data, features=[[1.], [2.]], target=[7, 9])
    np.savez(split, test=[1, 0])
    entry = dict(path=str(data), sha256=worker.digest(data))
    case = dict(split_file=str(split), split_sha256=worker.digest(split))
    x, y = worker.frozen_test(case, entry)
    np.testing.assert_array_equal(x, [[2.], [1.]])
    np.testing.assert_array_equal(y, [9, 7])
    if changed == 'split':
        np.savez(split, test=[0, 1])
    else:
        np.savez(data, features=[[3.], [4.]], target=[7, 9])
        with pytest.raises(RuntimeError, match='changed'):
            worker.request_prefix(entry)
    with pytest.raises(RuntimeError, match='changed'):
        worker.frozen_test(case, entry)
