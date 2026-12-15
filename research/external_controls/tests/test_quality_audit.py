from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from external_quality_core import audit_then_test,quality_close


def test_whole_cohort_audited_and_sealed_before_first_test():
    trace=[]
    rows=['a','b','c']
    def probe(r): trace.append(('probe',r)); return r+'-verified'
    def seal(values):
        assert values==['a-verified','b-verified','c-verified']
        trace.append(('seal',None))
        return 'sealed'
    def evaluate(r,a):
        assert a=='sealed' and trace[:4]==[('probe','a'),('probe','b'),('probe','c'),('seal',None)]
        trace.append(('test',r))
        return r+'-test'
    evidence,results=audit_then_test(rows,probe,seal,evaluate)
    assert results==['a-test','b-test','c-test'] and len(evidence)==3


def test_failed_audit_prevents_all_test_access():
    calls=[]
    def fail(r): raise RuntimeError('bad hash')
    with pytest.raises(RuntimeError,match='bad hash'):
        audit_then_test(['a'],fail,lambda x:calls.append(x),lambda *x:calls.append(x))
    assert not calls
    q=dict(loss=.1,f1_macro=.5,f1_weighted=.6)
    quality_close(q,q)
    with pytest.raises(RuntimeError): quality_close(dict(q,f1_macro=.5001),q)


@pytest.mark.parametrize('family', ['catboost', 'xgboost', 'tabpfn_auto', 'tabpfn_1'])
@pytest.mark.parametrize('save_delay,calibration_delay', [(1, 3), (7, 13)])
def test_prediction_time_excludes_persistence_and_calibration(
        family, save_delay, calibration_delay, tmp_path, monkeypatch):
    if sys.platform == 'win32':
        monkeypatch.setitem(sys.modules, 'resource', SimpleNamespace())
    import quality_worker as worker

    now = 0
    events = []

    def tick(name, seconds):
        nonlocal now
        events.append(name)
        now += seconds
        return now

    def predict_impl(x, **kwargs):
        tick('predict', len(x))
        return np.tile([[.25, .75]], (len(x), 1))

    def save(path, **kwargs):
        tick('save', save_delay)
        Path(path).write_bytes(b'model')

    def calibrate(*args):
        tick('calibrate', calibration_delay)
        return [dict(candidate_id=args[5])]

    class Model:
        classes_ = [0, 1]
        tree_count_ = n_estimators_ = 1
        inference_config_ = SimpleNamespace(MAX_NUMBER_OF_CLASSES=2)
        inference_precision = 'auto'
        predict_proba = predict = staticmethod(predict_impl)
        save_model = save_fit_state = staticmethod(save)

        def fit(self, *args):
            tick('fit', 17)
            return self

        def copy(self): return self
        def shrink(self, rounds): pass
        def __getitem__(self, key): return self
        def get_leaf_values(self): return [0]
        def get_tree_leaf_counts(self): return np.array([1])
        def get_dump(self, **kwargs): return ['{"leaf":0}']

    model = Model()
    cuda = SimpleNamespace(synchronize=lambda: tick('sync', 0), set_per_process_memory_fraction=lambda x: None,
                           memory_allocated=int, memory_reserved=int, max_memory_allocated=int, max_memory_reserved=int)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda, set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, 'catboost', SimpleNamespace(CatBoostClassifier=lambda **kw: model))
    monkeypatch.setitem(sys.modules, 'tabpfn', SimpleNamespace(TabPFNClassifier=lambda **kw: model))
    monkeypatch.setitem(sys.modules, 'xgboost', SimpleNamespace(
        train=lambda *a, **kw: model.fit(), DMatrix=lambda x, **kw: x))
    monkeypatch.setattr(worker, 'perf_counter', lambda: now)
    monkeypatch.setattr(worker, 'gpu_guard', lambda cfg: 10)
    monkeypatch.setattr(worker, 'digest', lambda path: 'ok')
    monkeypatch.setattr(worker, 'inventory', lambda model: {})
    monkeypatch.setattr(worker.np, 'savez_compressed', save)
    monkeypatch.setattr(worker, 'calibrated_rows', calibrate)
    monkeypatch.setattr(worker, 'choose', lambda rows: rows[0])
    cfg = dict(depths=[1], prefixes=[1], rounds=1, decision_grid=[], decision_shrinkage=[],
               environment_root=str(tmp_path), weights_revision='v', weights_filename='file',
               weights_bytes=1, weights_sha256='ok', torch_memory_fraction=.4)
    data = {k: (np.zeros((n, 4)), np.zeros(n)) for k, n in [('train', 7), ('calibration', 2), ('selection', 3)]}
    run = worker.tfm_family if family.startswith('tabpfn') else worker.native_family
    result = run(cfg, dict(outputs=2, seed=1), data, family, tmp_path)
    record = result['development_predictions'][result['chosen']['candidate_id']]
    assert record['prediction_seconds'] == 5
    assert record['calibration_seconds'] == calibration_delay
    assert record['io_seconds'] == 2 * save_delay
    assert result['fits'][0]['seconds'] == 17
    i = events.index('predict')
    assert events[i-1:i+3] == ['sync', 'predict', 'predict', 'sync']
