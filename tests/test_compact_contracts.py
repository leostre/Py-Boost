"""Two fixed stumps, no split search or data-dependent fitting."""
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.fixture
def compact():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA unavailable')
    from experiments.online_leaf_boosting import CompactLeafBoosting
    return cp, CompactLeafBoosting


def test_staged_prediction_rejects_missing_prefix_basis(compact):
    _, cls = compact
    model = cls.__new__(cls)
    with pytest.raises(NotImplementedError, match='basis'):
        model.predict_staged(np.zeros((1, 1)), iterations=[0])


@pytest.mark.parametrize('weights, full_rows, expected', [
    (None, True, [[3, 4], [3, 4]]),
    ([1, 1], True, [[3, 4], [3, 4]]),
    ([1, 3], True, [[5, 8], [5, 8]]),
    ([1, 3], False, [[4, 7], [2, 2]]),
])
def test_projection_reuses_weighted_leaf_rows(monkeypatch, compact, weights, full_rows, expected):
    cp, cls = compact
    from py_boost.gpu import tree
    rows = iter([1, 0])
    builder = tree.DepthwiseTreeBuilder([], max_depth=1, lambda_l2=1.,
        deterministic_leaf_values=True, full_leaf_values=full_rows,
        subsampler=lambda: cp.array([next(rows)], dtype=cp.uint64))
    monkeypatch.setattr(tree, 'depthwise_grow_tree',
                        lambda *a, **kw: (cp.zeros(2, cp.int32), []))
    model = cls.__new__(cls)
    model.params = {'target_splitter': 'Single'}
    model.callbacks = SimpleNamespace(before_train=lambda _: None, before_iteration=lambda _: None,
                                      after_iteration=lambda _: False, after_train=lambda _: None)
    model.nfeats, model.ntrees, model.warmup = 1, 2, 1
    model.es, model.gd_steps, model.lambda_l2 = 0, 1, 1.
    model.compact_mode, model.study_task = 'full', 'multilabel'
    model.base_score = cp.zeros(2, cp.float32)
    hess = cp.array([[1., 1.], [1., 2.]], dtype=cp.float32)
    model.loss = lambda y, pred: (cp.ones_like(hess), hess)
    train = dict(features_gpu=cp.zeros((2, 1), cp.uint8), target=None,
                 ensemble=cp.zeros_like(hess),
                 sample_weight=None if weights is None else cp.array(weights, cp.float32)[:, None])
    info = dict(data=dict(train=train, valid=dict(features_gpu=[], ensemble=[])),
                mempool=cp.get_default_memory_pool())
    model._fit(builder, info)
    np.testing.assert_array_equal([w[0] for w in model.full_weights], expected)
    np.testing.assert_array_equal(hess.get(), [[1, 1], [1, 2]])
    x = np.zeros((2, 1), np.float32)
    np.testing.assert_array_equal(model.predict(x), model.export().predict(x))
