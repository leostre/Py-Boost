"""Synthetic H-K5 process traces. No hardware query, workload or training."""
import json
import sys
from types import SimpleNamespace

import pytest

MIB = 1024**2


@pytest.fixture
def capacity(monkeypatch):
    # The Linux worker uses resource and /proc. Only exercise its report path here.
    if sys.platform == 'win32':
        monkeypatch.setitem(sys.modules, 'resource', SimpleNamespace())
    from experiments import model_bank_capacity
    return model_bank_capacity


def samples(*values):
    return [dict(time_ns=i*100, pid=42, gpu_uuid='GPU-a',
                 bytes=None if v is None else v*MIB) for i, v in enumerate(values)]


def worker(backend, trace=None):
    metric = dict(batch=1, jobs=1, traffic='uniform', requests=3,
                  per_task={'a': dict(p95_ms=1.)}, rss_peak_bytes=128*MIB,
                  gpu_process_bytes=1024*MIB, pool_used_peak_bytes=32*MIB)
    result = dict(family='full', backend=backend, k=1, metrics=[metric],
                  records=[dict(task_id='a')])
    if trace is not None:
        result['gpu_memory'] = dict(pid=42, gpu_uuid='GPU-a', interval_ns=100,
                                    samples=trace, loaded_index=0)
        metric['gpu_sample_range'] = [0, len(trace)-1]
    return result


@pytest.mark.parametrize('trace, expected', [
    (samples(2048, 1024), False), (samples(2048, None, 1024), False),
    (samples(1024, None, 1024), None), (samples(1024), None), (None, None),
    (samples(1024, 1024, 1024), None),
])
def test_capacity_report_keeps_peak_uncertainty(capacity, monkeypatch, tmp_path, trace, expected):
    source = tmp_path / 'bank.json'
    source.write_text('{}')
    monkeypatch.setattr(capacity, 'locked_json', lambda *_: {})
    monkeypatch.setattr(capacity, 'frozen_quality', lambda *_: [
        dict(task_id='a', family='full', development_pass=True, test_quality_pass=True)])
    def fake_worker(command, **kwargs):
        backend = command[-3]
        capacity.write_report(tmp_path / command[-1], worker(backend, trace))
    monkeypatch.setattr(capacity.subprocess, 'run', fake_worker)
    events = []
    monkeypatch.setattr(capacity, 'emit', lambda event, **data: events.append(data))
    config = dict(bank_source_manifest=str(source), bank_source_manifest_sha256='stub',
                  bank_k=[1], bank_ram_budgets_mib=[512], bank_gpu_budgets_mib=[1536],
                  bank_slo_ms=[10])
    capacity.model_bank_capacity(config, {}, tmp_path)
    rows = json.loads((tmp_path / 'report.json').read_text())['constraints']
    for row in rows:
        wanted = True if row['backend'] == 'cpu' else expected
        assert row['memory_pass'] is wanted
        assert row['tasks'][0]['pass_all'] is wanted
        assert row['all_tasks_pass'] is wanted
        assert row['tasks_passing'] == (None if wanted is None else int(wanted))
    assert events[-1]['all_current_hardware_fit'] is expected


def test_process_sample_limit_is_distinct_from_peak_and_pool():
    from experiments.model_bank_memory import memory_status
    w = worker('gpu', samples(3, 5, 4, 5, 6, 5, 4, 7, 5, 2000, 3, 4))
    w['gpu_memory']['loaded_index'] = 2
    m = w['metrics'][0]
    m.update(gpu_warmup_range=[3,5], gpu_sample_range=[6,8], pool_used_peak_bytes=3000*MIB)
    result = memory_status(w, m, 128, 7)
    assert result['ram_pass'] and result['gpu_sampled_max_pass']
    assert result['gpu_process_sampled_max_bytes'] == 7*MIB
    assert result['gpu_peak_pass'] is result['memory_pass'] is None
    assert memory_status(w, m, 127, 7)['memory_pass'] is False
    assert memory_status(w, m, 128, 6)['memory_pass'] is False
    assert memory_status(w, None, 128, 7)['memory_pass'] is False  # other profile
    for i in [1, 4]:
        w['gpu_memory']['samples'][i]['bytes'] = 8*MIB
        assert memory_status(w, m, 128, 7)['memory_pass'] is False
        w['gpu_memory']['samples'][i]['bytes'] = 5*MIB


@pytest.mark.parametrize('bad', [
    dict(pid=8, bytes=999*MIB), dict(gpu_uuid='GPU-b', bytes=999*MIB), dict(bytes=None),
    dict(bytes=-1), dict(time_ns=900), dict(time_ns=100),
])
def test_bad_identity_or_gaps_invalidate_polling(bad):
    from experiments.model_bank_memory import memory_status, trace_summary
    w = worker('gpu', samples(1, 2, 1, 2, 1, 2))
    t = w['gpu_memory']
    t['loaded_index'] = 2
    t['samples'][4].update(bad)
    assert not trace_summary(t)['polling_complete']
    result = memory_status(w, w['metrics'][0], 200, 8)
    assert result['gpu_process_sampled_max_bytes'] == 2*MIB
    assert result['gpu_sampled_max_pass'] is result['memory_pass'] is None


@pytest.mark.parametrize('backend, peak, status', [
    ('cpu', 2, True), ('gpu', 2, False), ('gpu', 1, None)])
def test_allocation_counts_keep_unknown_tasks_and_known_failures(capacity, backend, peak, status):
    from experiments.bank_allocation_study import execution_result
    w = worker(backend, samples(peak, None, 1))
    config = dict(allocation_ram_mib=512, allocation_gpu_mib=1, allocation_slo_ms=5)
    result = execution_result(w, [dict(task_id='a')]*3,
                              [dict(test_quality_pass=True), dict(test_quality_pass=False), None],
                              config)
    assert result['pass_all'] == [status, False, False]
    assert result['all_tasks_pass'] is False
    assert result['qualified_served'] == (None if status is None else int(status))
    assert result['tasks_unknown'] == int(status is None)
    assert result['tasks_confirmed'] == int(status is True)


def test_container_pid_mapping_requires_host_procfs(monkeypatch):
    from experiments import model_bank_memory as memory
    proc = SimpleNamespace(st_ino=0xEFFFFFFC)
    monkeypatch.setattr(memory, 'os', SimpleNamespace(stat=lambda _: proc, getpid=lambda: 7))
    monkeypatch.setattr(memory, 'Path', lambda _: SimpleNamespace(read_text=lambda:'NSpid: 42 7'))
    assert memory.host_pid() == 42
    proc.st_ino = 111
    assert memory.host_pid() is None


def test_monitor_handles_missing_foreign_duplicate_and_failed_samples(monkeypatch):
    from experiments import model_bank_memory as memory
    from subprocess import TimeoutExpired
    lines = iter(['GPU-a, 42, 2048\nGPU-b, 42, 33\nGPU-a, 2, 3', 'GPU-a, 7, 5',
                  'GPU-b, 42, 9', 'GPU-a, 42, 1\nGPU-a, 42, 2', 'GPU-a, 42, N/A',
                  TimeoutExpired('synthetic', 1), 'GPU-a, 42, 1024'])
    def query(option, *args):
        if option == '--query-gpu=uuid':
            assert args == ('--id=0000:01:00.0',)
            return 'GPU-a'
        row = next(lines)
        if isinstance(row, Exception):
            raise row
        return row
    monkeypatch.setattr(memory, '_query', query)
    monkeypatch.setattr(memory, 'host_pid', lambda: 42)
    device = SimpleNamespace(pci_bus_id='0000:01:00.0')
    with pytest.raises(ValueError):
        memory.GpuMonitor(device, 0)
    with memory.GpuMonitor(device, 60000) as monitor:
        for _ in range(5):
            monitor.mark()
    assert not monitor.thread.is_alive()
    assert monitor.trace['missing_samples'] == 5
    assert monitor.trace['sampled_max_bytes'] == 2048*MIB
    assert monitor.trace['samples'][-1]['bytes'] == 1024*MIB
    assert not monitor.trace['polling_complete']


@pytest.mark.parametrize('peaks', [(222, 111), (111, 222)])
def test_worker_keeps_profile_pool_counters_separate(capacity, monkeypatch, tmp_path, peaks):
    from contextlib import nullcontext
    from itertools import count
    import numpy as np
    from experiments import traversal_leaf_gpu, uniform_threshold_core
    from experiments.model_bank_memory import memory_status

    # Synthetic wall clock and allocator. No CUDA, nvidia-smi, real models or benchmarks.
    ticks = count(100, 100)
    monkeypatch.setattr(capacity, 'time', SimpleNamespace(perf_counter_ns=lambda: next(ticks)))
    monkeypatch.setattr(capacity, 'resource', SimpleNamespace(
        RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=10)))
    monkeypatch.setattr(capacity, 'RssPeak', lambda: nullcontext(SimpleNamespace(peak=10)))
    monkeypatch.setattr(capacity, 'rss_bytes', lambda: 10)
    monkeypatch.setattr(capacity, 'gpu_items', lambda runtime: [])
    monkeypatch.setattr(capacity, 'emit', lambda *args, **kwargs: None)
    pool = SimpleNamespace(used=10, used_bytes=lambda:pool.used, total_bytes=lambda:pool.used+2,
                           free_all_blocks=lambda:None)
    def use(allocator):
        pool.allocate = allocator
        return nullcontext()
    fake_cuda = SimpleNamespace(get_allocator=lambda:lambda size:None,
        using_allocator=use, get_current_stream=lambda:SimpleNamespace(synchronize=lambda:None),
        Device=lambda _:nullcontext(), Stream=lambda **kw:nullcontext())
    cp = SimpleNamespace(cuda=fake_cuda, get_default_memory_pool=lambda:pool)
    amounts = iter([None, 444, *peaks])  # probe, warm-up, then each profile
    def predict(x):
        size = next(amounts)
        if size:
            pool.used = size
            pool.allocate(size)
            pool.used = 10
        return x
    monkeypatch.setattr(traversal_leaf_gpu, 'TraversalLeafGpu',
                        lambda *_:SimpleNamespace(predict=predict))
    teacher = SimpleNamespace(base=SimpleNamespace(bias=[0]), predict=lambda x:x)
    monkeypatch.setattr(uniform_threshold_core.ThresholdModel, 'load', lambda _:teacher)
    data = tmp_path / 'features.npz'
    np.savez(data, features=np.array([[1.]], dtype=np.float32))
    record = dict(path=str(data), sha256=capacity.sha256(data))
    row = dict(**record, data=record, dataset='toy', task_id='a', seed=1, development_pass=True)
    trace = dict(pid=42, gpu_uuid='GPU-a', interval_ns=100, samples=samples(1))
    readings = iter([5, 6, 7, 9, 8, 2, 1])
    def mark():
        i = len(trace['samples'])
        trace['samples'].append(dict(pid=42, gpu_uuid='GPU-a', time_ns=100*i, bytes=next(readings)*MIB))
        return i
    monitor = SimpleNamespace(trace=trace, mark=mark)
    report = capacity._measure_bank(dict(bank_batches=[1], bank_concurrency=[1], bank_requests=1),
                                    [row], 'full', 'gpu', cp, monitor)
    report['gpu_memory'] = trace
    assert trace['before_load_bytes'] == MIB and trace['after_load_bytes'] == 5*MIB
    assert [m['pool_used_peak_bytes'] for m in report['metrics']] == list(peaks)
    assert [m['pool_reserved_peak_bytes'] for m in report['metrics']] == [v+2 for v in peaks]
    assert [m['pool_allocation_count'] for m in report['metrics']] == [1, 1]
    assert [m['gpu_process']['sampled_max_bytes'] for m in report['metrics']] == [9*MIB, 2*MIB]
    assert [memory_status(report,m,512,8)['memory_pass'] for m in report['metrics']] == [False,None]


def test_matched_banks_preserve_legacy_snapshot_uncertainty(capacity, monkeypatch, tmp_path):
    import numpy as np
    from experiments import matched_bank_serving as serving
    source = tmp_path / 'matched.json'
    source.write_text('{}')
    records = [dict(family=f, dataset='toy', task_id=str(i), path=str(source), data={},
                    sha256=capacity.sha256(source), development_pass=True)
               for f in serving.FAMILIES for i in range(5)]
    monkeypatch.setattr(serving, 'locked_json', lambda *_:dict(records=records, input_locks={}))
    def fake_worker(command, **kwargs):
        w = worker(command[-3])
        w.update(family=command[-4], records=[dict(task_id='0')])
        w['metrics'][0].update(per_task={'0':dict(p95_ms=1.)},gpu_process_bytes=MIB)
        serving.write_report(tmp_path / command[-1], w)
    monkeypatch.setattr(serving.subprocess, 'run', fake_worker)
    monkeypatch.setattr(serving, 'load_expanded', lambda *_:(np.zeros(1), np.zeros(1)))
    monkeypatch.setattr(serving, 'load_roles', lambda *_:dict(test=[0]))
    monkeypatch.setattr(serving.ThresholdModel, 'load', lambda _: SimpleNamespace(decision_shifts=[]))
    monkeypatch.setattr(serving, 'raw', lambda *_:None)
    monkeypatch.setattr(serving, 'calibrated_quality', lambda *_:dict(loss=1, f1_macro=1, f1_weighted=1))
    report = {}
    serving.matched_bank_serving(dict(bank_source_manifest=str(source),
                                     bank_source_manifest_sha256='stub'), report, tmp_path)
    assert len(report['constraints']) == 16
    for row in report['constraints']:
        expected = True if row['backend']=='cpu' else None
        assert row['memory_pass'] is row['tasks'][0]['pass_all'] is expected
        assert row['tasks_passing'] == (1 if expected else None)
