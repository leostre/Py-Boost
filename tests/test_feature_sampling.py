import numpy as np
import pytest

from py_boost.sampling.features import FEATURE_SCORES


@pytest.mark.parametrize('mode', FEATURE_SCORES)
def test_pair_scores(mode):
    x = np.array([[0, 7], [1, 7], [2, 7]], dtype=np.float32)
    g = np.array([[2, .1], [1, .1], [0, .1]], dtype=np.float32)
    expected = {
        'topk_product': [[1, .3], [21, 2.1]],
        'topk_centered_product': [[2, 0], [0, 0]],
        'topk_correlation': [[1, 0], [0, 0]],
    }
    np.testing.assert_allclose(FEATURE_SCORES[mode](x, g), expected[mode], atol=1e-6)


@pytest.fixture
def tree_module(monkeypatch):
    pytest.importorskip('cupy')
    from py_boost.gpu import tree
    monkeypatch.setattr(tree, 'cp', np)
    return tree


@pytest.mark.parametrize('scope, expected', [('full', 2), ('on_selection', 1)])
def test_builder_passes_ranked_features_to_histograms(tree_module, monkeypatch, scope, expected):
    from py_boost.gpu.sketch_boost import SketchBoost

    # Feature 2 wins on all outputs. On output 0 feature 0 wins overall,
    # but feature 1 wins on the two structure rows.
    x = np.array([[0, 0, 1], [0, 1, 0], [4, 0, 0]], dtype=np.uint8)
    g = np.array([[0, -20], [-1, 0], [1, 0]], dtype=np.float32)
    rows = np.array([0, 1], dtype=np.uint64)
    model = SketchBoost('mse', colsample=.5, sketch_method=None,
                        feature_sampling=scope, feature_sampling_mode='topk_product')
    model._infer_params()
    builder = tree_module.DepthwiseTreeBuilder(
        [None] * 3, colsampler=model.colsample, subsampler=lambda: rows,
        multioutput_sketch=lambda grad, hess: (grad[:, :1], hess[:, :1]),
        feature_sampling=model.params['feature_sampling'],
        feature_sampling_mode=model.params['feature_sampling_mode'],
    )

    class ReachedHistogram(Exception):
        pass

    def capture(tree, group, features, grad, hess, actual_rows, cols, *args, **kwargs):
        np.testing.assert_array_equal(actual_rows, rows)
        np.testing.assert_array_equal(grad, g[:, :1])
        np.testing.assert_array_equal(cols, [expected])
        assert cols.dtype == np.uint64
        raise ReachedHistogram

    monkeypatch.setattr(tree_module, 'depthwise_grow_tree', capture)
    with pytest.raises(ReachedHistogram):
        builder.build_tree(x, g, np.ones_like(g))


def test_feature_budget_and_ties(tree_module):
    x = np.ones((3, 5), dtype=np.uint8)
    g = np.zeros((3, 2), dtype=np.float32)
    results = []
    for mode in FEATURE_SCORES:
        builder = tree_module.DepthwiseTreeBuilder([None] * 5, colsampler=.6, feature_sampling_mode=mode)
        selected = builder._rank_features(x, g)
        assert np.unique(selected).size == 3
        results.append(selected)
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])


@pytest.mark.parametrize('scope', ['full', 'on_selection'])
@pytest.mark.parametrize('mode', ['uniform', *FEATURE_SCORES])
def test_sketchboost_fit_gpu(scope, mode, monkeypatch):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('CUDA device required')
    from py_boost.gpu import tree
    from py_boost.gpu.sketch_boost import SketchBoost

    rng = np.random.default_rng(16)
    x = rng.normal(size=(128, 9)).astype(np.float32)
    y = np.argmax(x[:, :3], axis=1)
    model = SketchBoost('crossentropy', ntrees=2, lr=.2, max_depth=2,
                        subsample=.5, colsample=.5, sketch_outputs=2,
                        sketch_method='rand',
                        feature_sampling=scope, feature_sampling_mode=mode)
    grow_tree = tree.depthwise_grow_tree
    calls = []

    def capture(tree, group, x, grad, hess, rows, cols, *args, **kwargs):
        assert len(rows) == 64 and grad.shape[1] == 2
        assert np.unique(cols.get()).size == len(cols) == 4
        calls.append(group)
        return grow_tree(tree, group, x, grad, hess, rows, cols, *args, **kwargs)

    monkeypatch.setattr(tree, 'depthwise_grow_tree', capture)
    model.fit(x, y)
    assert len(calls) == 2
    predictions = model.predict(x)
    assert predictions.shape == (128, 3) and np.isfinite(predictions).all()
