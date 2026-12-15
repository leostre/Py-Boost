"""GPU regression tests for MDOB snapshots with fixed splits, trees and head."""
import gc
import io
import pickle
import sys
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from sklearn.model_selection import train_test_split


@pytest.fixture
def mdob(monkeypatch):
    cp = pytest.importorskip("cupy")
    if not cp.is_available():
        pytest.skip("CUDA device required")
    # Clustering is fixed. Avoid a dependency on the optional NNDescent package.
    if "pynndescent" not in sys.modules:
        monkeypatch.setitem(sys.modules, "pynndescent", SimpleNamespace(NNDescent=None))
    from py_boost.gpu import mdob_multibranch as m
    from py_boost.gpu.boosting import GradientBoosting
    from py_boost.gpu.tree import DepthwiseTreeBuilder, Tree

    def quantize(self, x, valid):
        borders = [np.arange(64, dtype=np.float32)] * x.shape[1]
        return x.astype(np.uint8), 64, borders, [v["X"].astype(np.uint8) for v in valid]

    def fixed_tree(self, x, grad, hess, weight, grad_fn, *valid):
        tree = Tree(3, 2, 1)
        tree.feats[0, 0] = 0
        tree.split[0, 0] = [1, 2]
        tree.val_splits = np.array([[8.5, 0, 0]], np.float32)
        tree.leaves = np.array([[0], [0], [1]], np.int32)
        tree.group_index = np.zeros(2, np.uint64)
        tree.values = np.array([[1, 2], [-1, -2]], np.float32) / 8

        def score(rows):
            return cp.asarray(tree.values)[(rows[:, 0] > 8).astype(cp.int32)]

        return tree, None, score(x), None, [score(v) for v in valid]

    def fixed_groups(self, count, root):
        n = root.multioutput_sketch.full_grad_hist.shape[0]
        return [np.arange(i, n, count) for i in range(count)]

    def fixed_head(self, x, y):
        self.weights = cp.arange(1, 13, dtype=cp.float64).reshape(6, 2) / 100
        self.bias = cp.array([0., .125])
        return self

    monkeypatch.setattr(GradientBoosting, "quantize", quantize)
    monkeypatch.setattr(DepthwiseTreeBuilder, "build_tree", fixed_tree)
    monkeypatch.setattr(m.MultilabelLogisticRegressionGPU, "fit", fixed_head)
    for cls in (m.DataClusterMDOB, m.RealMDOB_staged):
        monkeypatch.setattr(cls, "_analize_root", fixed_groups)
    return m


def make(cls, warm):
    return cls(loss="mse", ntrees=5, es=0, n_branches=2, branching_threshold=1000, warm_start=warm)


def split(rows):
    return train_test_split(rows, test_size=.25, random_state=1)


@pytest.fixture
def data():
    x = np.arange(24, dtype=np.float32)[:, None] + np.array([0, 1], np.float32)
    return x, (x % 7) / 8


def scores(x, y, rows, trees):
    values = np.broadcast_to(y[rows].mean(axis=0), y.shape).copy()
    step = np.where(x[:, :1] < 8.5, 1, -1) * np.array([.125, .25])
    for _ in range(trees):
        values += step
    return values


def check_prediction(model, x, y, branch_size):
    train, _ = split(np.arange(len(x)))
    blocks = [scores(x, y, split(train[i::2])[0], branch_size) for i in range(2)]
    features = np.hstack([*blocks, scores(x, y, train, 2)])
    np.testing.assert_array_equal(model.train_y, y[train])
    np.testing.assert_array_equal(model.total_preds.get(), features[train])
    logits = features @ (np.arange(1, 13).reshape(6, 2) / 100) + [0, .125]
    actual = model.predict(x)
    np.testing.assert_allclose(actual, 1 / (1 + np.exp(-logits)), rtol=0, atol=2e-15)
    np.testing.assert_array_equal(model.predict(x[::-1].copy()), actual[::-1])
    return actual


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_full_model_round_trip(mdob, data, staged, warm):
    cls = mdob.RealMDOB_staged if staged else mdob.DataClusterMDOB
    x, y = data
    model = make(cls, warm).fit(x, y, eval_size=.25)
    size = 1 if staged else 2
    expected = check_prediction(model, x, y, size)
    for _ in range(2):
        # Do not keep training pools alive or strip fields before serialization.
        gc.collect()
        model = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(check_prediction(model, x, y, size), expected)
    if staged:
        model.fit_branches(x, y, eval_size=.25)
        np.testing.assert_array_equal(check_prediction(model, x, y, size), expected)
    with pytest.raises(ValueError):
        model.fit(x, y, eval_size=1.5)
    with pytest.raises(ValueError, match="head"):
        model.predict(x)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("column", [False, True])
def test_staged_weighted_bce_after_root_reload(mdob, data, warm, column):
    x, _ = data
    ids = x[:, 0]
    y = np.column_stack((ids % 2, ids % 3 == 0))
    weights = ids + 1
    supplied = weights[:, None] if column else weights
    params = dict(loss="multilabel", metric="bce", ntrees=5, es=0, n_branches=2,
                  branching_threshold=1000, warm_start=warm)
    direct = mdob.RealMDOB_staged(**params).fit(x, y, supplied, eval_size=.25)
    snapshot = io.BytesIO()
    direct.save_root(snapshot)
    snapshot.seek(0)
    resumed = mdob.RealMDOB_staged(**params).load_root(snapshot)
    resumed.fit_branches(x, y, supplied, eval_size=.25)

    train, _ = split(np.arange(len(x)))
    step = np.where(x[:, :1] < 8.5, 1, -1) * np.array([.125, .25])
    for i in range(2):
        rows, valid = split(train[i::2])
        p = y[train if warm else rows].astype(float).mean(axis=0)
        logits = np.log(p / (1 - p)) + (3 if warm else 1) * step[valid]
        losses = np.logaddexp(0, logits) - y[valid] * logits
        expected = np.average(losses.mean(axis=1), weights=weights[valid])
        for model in (direct, resumed):
            assert model.branches[i].history[0][0] == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("legacy", [False, True], ids=["native", "legacy"])
@pytest.mark.parametrize("warm", [False, True])
def test_root_round_trip_and_resume(mdob, data, monkeypatch, warm, legacy):
    x, y = data
    cls = mdob.RealMDOB_staged
    direct = make(cls, warm).fit(x, y, eval_size=.25)
    expected = check_prediction(direct, x, y, 1)
    train, valid = split(np.arange(len(x)))
    root_scores = scores(x, y, train, 2)
    root = make(cls, warm).fit_root(x, y, eval_size=.25)
    snapshot = io.BytesIO()
    gc.collect()
    if legacy:
        # Reproduce a reduced legacy snapshot independently of save_root.
        joblib.dump({
            "root_model": root.root,
            "root_build_info": {"data": {"train": {"ensemble": mdob.cp.asarray(root_scores[train])}}},
            "root_borders": root.root_borders,
            "root_max_bin": root.root_max_bin,
            "root_train_idx": root.root_train_idx,
            "root_eval_idx": root.root_eval_idx,
            "n_classes": root.n_classes,
        }, snapshot)
    else:
        root.save_root(snapshot)
    del root
    gc.collect()

    # Fixed trees ignore the initial ensemble. Check both partitions at entry.
    fit = mdob.HistoryBasedBoostingModel._fit
    branch = 0

    def check_initial(self, builder, info):
        nonlocal branch
        rows, heldout = split(train[branch::2])
        branch += 1
        base = y[rows].mean(axis=0)
        for part, indices in (("train", rows), ("valid", heldout)):
            initial = info["data"][part]["ensemble"]
            values = initial if part == "train" else initial[0]
            start = root_scores[indices] if warm else np.broadcast_to(base, (len(indices), 2))
            np.testing.assert_array_equal(values.get(), start)
        return fit(self, builder, info)

    monkeypatch.setattr(mdob.HistoryBasedBoostingModel, "_fit", check_initial)
    for model in (make(cls, warm), direct):
        snapshot.seek(0)
        model.load_root(snapshot)
        np.testing.assert_array_equal(model.root_train_idx, train)
        np.testing.assert_array_equal(model.root_eval_idx, valid)
        assert not model.branches and model.head.weights is None
        with pytest.raises(ValueError, match="head"):
            model.predict(x)
        branch = 0
        model.fit_branches(x, y, eval_size=.25)
        assert branch == 2
        np.testing.assert_array_equal(check_prediction(model, x, y, 1), expected)


@pytest.mark.parametrize("staged", [False, True])
def test_legacy_prediction_state(mdob, data, staged):
    cls = mdob.RealMDOB_staged if staged else mdob.DataClusterMDOB
    x, y = data
    model = make(cls, True).fit(x, y, eval_size=.25)
    # Simulate the old prediction-only schema separately from native round trips.
    del model._head_fitted
    if staged:
        model.root_build_info = None
    loaded = pickle.loads(pickle.dumps(model))
    check_prediction(loaded, x, y, 1 if staged else 2)
    with pytest.raises(ValueError):
        loaded.fit(x, y, eval_size=1.5)
    with pytest.raises(ValueError, match="head"):
        loaded.predict(x)
