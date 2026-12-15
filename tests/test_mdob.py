"""Exercise MDOB orchestration on CPU with fixed tree increments and split IDs."""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import pickle
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


class Score(np.ndarray):
    def get(self):
        return np.asarray(self)


class Tree:
    ngroups = 1

    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    def predict(self, X, pred, leaves):
        pred += self.value

    def to_device(self):
        pass

    def reformat(self, **kwargs):
        pass


class Builder:
    def __init__(self, *args, **kwargs):
        pass

    def build_tree(self, X, grad, *args):
        return grad


class Sketch:
    """Only replace input preparation and tree construction. Keep MDOB's fit loop."""

    def fit(self, X, y):
        builder, info = self._create_build_info(None, X, X, y, None, 2, [], [
            dict(X=X, y=y, sample_weight=None)], [X])

        def fixed_tree(values):
            values = iter(values)

            def build(*args):
                tree = Tree(next(values))
                delta = np.broadcast_to(tree.value, y.shape)
                return tree, None, delta, None, [delta]
            return build

        builder.build_tree = fixed_tree(self.increments)
        info["ortho_builder"].build_tree = fixed_tree(self.ortho_increments)
        self._fit(builder, info)
        return self


class Pool:
    malloc = None

    def free_all_blocks(self):
        pass


@pytest.fixture
def gpu_sources(monkeypatch):
    # Load the source files without importing optional CUDA, GPU kernels or clustering.
    def stub(name, **attrs):
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def load(name):
        path = Path(__file__).parents[1] / "py_boost" / "gpu" / (name + ".py")
        spec = importlib.util.spec_from_file_location("py_boost.gpu." + name, path)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
        return mod

    cp = stub("cupy", __getattr__=lambda name: getattr(np, name))
    cp.random = SimpleNamespace(seed=lambda _: None)
    cp.get_default_memory_pool = Pool
    cp.cuda = SimpleNamespace(
        get_current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
        MemoryPool=Pool,
        using_allocator=lambda allocator: nullcontext())
    stub("py_boost", __path__=[str(Path(__file__).parents[1] / "py_boost")])
    stub("py_boost.gpu")
    stub("py_boost.gpu.sketch_boost", SketchBoost=Sketch)
    stub("py_boost.gpu.tree", DepthwiseTreeBuilder=Builder)
    stub("py_boost.gpu.utils", pad_and_move=np.asarray, validate_input=lambda *args: args)
    stub("py_boost.gpu.base", Ensemble=object)
    stub("py_boost.gpu.history_boosting", HistoryBasedBoostingModel=object)
    stub("py_boost.gpu.accumulation.history_callback", FullGHistorySampling=object)
    stub("pynndescent", NNDescent=None)
    stub("cupyx.scipy.sparse.linalg", svds=None)
    sparse = stub("cupyx.scipy.sparse")
    scipy = stub("cupyx.scipy", sparse=sparse)
    stub("cupyx", scipy=scipy)
    return stub, load, cp


@pytest.fixture
def modules(gpu_sources):
    _, load, _ = gpu_sources
    return load("mdob"), load("mdob_seq"), load("mdob_multibranch")


def model_with_trees(cls, base, original, ortho, alpha):
    model = cls.__new__(cls)
    model.base_score = np.atleast_1d(np.asarray(base, np.float32))
    model.models = [Tree(v) for v in original]
    model.ortho_branch = [Tree(v) for v in ortho]
    model.alpha = alpha
    model._on_device = False
    model.postprocess_fn = lambda p: p
    return model


@pytest.mark.parametrize("base,weights", [(0, [0, .5]), (3, [0, 1]), (-2, [1, 0]), (1, [-.5, 1.5])])
def test_additive_increments_every_prefix(modules, base, weights):
    mdob, _, _ = modules
    x = np.zeros((3, 1), np.float32)
    original, ortho = [1, 0], [0, 2]
    for k in range(3):
        model = model_with_trees(mdob.MDOB, base, original[:k], ortho[:k], weights[:k])
        expected = base + sum((1 - weights[i]) * original[i] + weights[i] * ortho[i] for i in range(k))
        calls = []
        model.postprocess_fn = lambda p: calls.append(p.copy()) or (p + 5)
        result = model.predict(x)
        assert len(calls) == 1
        np.testing.assert_array_equal(calls[0], np.full((3, 1), expected))
        np.testing.assert_array_equal(result, calls[0] + 5)
        assert result.dtype == np.float32


@pytest.mark.parametrize("attr", ["models", "ortho_branch", "alpha"])
def test_branch_length_mismatch_is_not_silently_truncated(modules, attr):
    mdob, _, _ = modules
    model = model_with_trees(mdob.MDOB, 0, [1], [2], [.5])
    getattr(model, attr).clear()
    with pytest.raises(ValueError):
        model.predict(np.zeros((1, 1)))


def test_validation_accumulator_preserves_small_increment(modules):
    mdob, _, _ = modules
    model = model_with_trees(mdob.MDOB, 0, [1e8, 1, -1e8], [0, 0, 0], [0, 0, 0])
    assert model.predict(np.zeros((1, 1))).item() == 1


class Loss:
    def preprocess_input(self, y):
        return y

    def base_score(self, y):
        return np.zeros(y.shape[1], np.float32).view(Score)

    def __call__(self, y, pred):
        return pred - y, np.ones_like(y)


class Callbacks:
    def __init__(self, model, keep):
        self.model, self.keep = model, keep
        self.validation = []

    def before_train(self, info):
        self.validation.clear()

    def before_iteration(self, info):
        pass

    def after_iteration(self, info):
        self.validation.append(info["data"]["valid"]["ensemble"][0].copy())
        return False

    def after_train(self, info):
        # Same pruning boundary as EarlyStopping.after_train.
        self.model.models = self.model.models[:self.keep]


def fixed_model(cls, original, ortho, keep):
    model = model_with_trees(cls, 0, [], [], [])
    model.loss = Loss()
    model.ntrees = len(original)
    model.params = {"debug": False}
    model.callbacks = Callbacks(model, keep)
    model.increments, model.ortho_increments = original, ortho
    for name in ("seed", "use_hess", "colsample", "subsample", "target_splitter",
                 "multioutput_sketch", "gd_steps", "lr", "min_gain_to_split",
                 "min_data_in_leaf", "lambda_l2", "max_depth"):
        setattr(model, name, 1)
    return model


def test_repeated_fit_keeps_only_current_prefix_and_matches_validation(modules):
    mdob, _, _ = modules
    x = np.zeros((2, 1))
    first, second = np.ones_like(x), np.full_like(x, .25)

    def fresh():
        return fixed_model(mdob.MDOB, [1., 0., 4.], [0., 2., 9.], 2)

    model = fresh().fit(x, first)
    old_weight = model.alpha[1]
    model.predict(x)  # exercise reuse after device transfer
    model.fit(x, second)
    reference = fresh().fit(x, second)
    assert len(model.alpha) == len(model.models) == len(model.ortho_branch) == 2
    assert old_weight != model.alpha[1]
    np.testing.assert_array_equal(model.alpha, reference.alpha)
    np.testing.assert_array_equal(model.predict(x), reference.predict(x))
    np.testing.assert_allclose(model.predict(x), model.callbacks.validation[1], rtol=1e-6)


def test_scalar_solver_orientation_and_recorded_validation_weight(modules):
    mdob, _, _ = modules
    x = np.zeros((1, 1), dtype=np.float32)
    beta = mdob.lstsqr(x + 1, x, x + .25)
    assert beta == pytest.approx(.25 / (1 + 1e-6))
    # Legacy scalar training uses the result on the orthogonal increment.
    model = fixed_model(mdob.MDOB, [1., 0.], [0., 2.], 2).fit(x, x + .25)
    assert model.alpha[1] == pytest.approx(beta)
    assert model.callbacks.validation[1].item() == pytest.approx(1 + 2 * beta)


@pytest.mark.parametrize("keep", [1, 2])
def test_separate_beta_matches_independent_column_fit_on_retained_trees(modules, keep):
    mdob, _, _ = modules
    x = np.zeros((1, 1))
    original = np.array([1., 0., 2., 4.])
    ortho = np.array([0., 1., 2., 0.])
    target = np.array([[1., 1., 3., 1.]])
    model = fixed_model(mdob.MDOBSepAlpha, [original, original + 3], [ortho, ortho - 1], keep)
    model.fit(x, target)
    if keep == 2:
        original, ortho = 2 * original + 3, 2 * ortho - 1
    # Solve the regularized scalar problems by augmenting each system with sqrt(epsilon).
    beta = np.array([np.linalg.lstsq([[a-b], [1e-3]], [y-b, 0.], rcond=None)[0][0]
                     for a, b, y in zip(original, ortho, target[0])])
    assert len(model.models) == len(model.ortho_branch) == keep
    np.testing.assert_allclose(model.alpha, beta, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(model.predict(x)[0], beta * original + (1-beta) * ortho,
                               atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("values,threshold,kept", [
    ([3., 1.], .75, 1), ([3., 1.], .76, 2), ([3., 1.], 1., 2),
    ([1.], 1., 1), ([0., 0.], 1., 0), ([3., 1., 0.], 1., 2),
    ([1., 1e-9], 1., 2), ([3., 1.], 0., 0),
])
def test_shortest_singular_prefix_and_complement(modules, values, threshold, kept):
    _, seq, _ = modules
    builder = seq.ApproxDepthwiseTreeBuilder()
    grad = np.diag(np.asarray(values, np.float32))
    with np.errstate(divide="raise", invalid="raise"):
        straight, ortho = [builder.build_tree(None, grad, None, singular_thr=threshold, mode=m)
                           for m in ("straight", "ortho")]
    expected = grad.copy()
    expected[kept:] = 0
    np.testing.assert_array_equal(straight, expected)
    np.testing.assert_array_equal(ortho, grad - expected)
    np.testing.assert_array_equal(straight + ortho, grad)
    assert straight.dtype == grad.dtype == ortho.dtype


def test_rectangular_gradient_reconstruction(modules):
    _, seq, _ = modules
    builder = seq.ApproxDepthwiseTreeBuilder()
    grad = np.array([[1., 2.], [3., 1.], [0., -2.]], dtype=np.float32)
    straight, ortho = [builder.build_tree(None, grad, None, singular_thr=.5, mode=m)
                       for m in ("straight", "ortho")]
    assert np.linalg.matrix_rank(straight) == np.linalg.matrix_rank(ortho) == 1
    np.testing.assert_allclose(straight + ortho, grad, atol=1e-6, rtol=1e-6)
    assert abs(np.sum(straight * ortho)) < 1e-6


@pytest.mark.parametrize("threshold", [-.01, 1.01, float("nan")])
def test_invalid_singular_threshold(modules, threshold):
    _, seq, _ = modules
    with pytest.raises(ValueError, match="singular_thr"):
        seq.ApproxDepthwiseTreeBuilder().build_tree(None, np.eye(2), None, singular_thr=threshold)


class Branch:
    models = []

    def __init__(self, **kwargs):
        self.initial = None

    def predict(self, x):
        # The public prediction is intentionally different from the raw fit buffer.
        return (x + 1.) / 100.

    def _infer_params(self):
        pass

    def quantize(self, x, eval_sets):
        return x, 2, [], [e["X"] for e in eval_sets]

    def _create_build_info(self, pool, x, enc, y, w, max_bin, borders, eval_sets, eval_enc):
        np.testing.assert_array_equal(enc, x)
        assert len(eval_enc) == len(eval_sets)
        for encoded, data in zip(eval_enc, eval_sets):
            np.testing.assert_array_equal(encoded, data["X"])
        train = dict(X=x, y=y, sample_weight=w, ensemble=np.zeros_like(y))
        valid = dict(ensemble=[np.zeros_like(e["y"]) for e in eval_sets])
        return None, dict(data=dict(train=train, valid=valid), eval_sets=eval_sets)

    def _fit(self, builder, info):
        train, valid = info["data"]["train"], info["data"]["valid"]
        self.initial = [(train, train["ensemble"].copy())]
        train["ensemble"][:] = train["X"] + 100
        assert len(info["eval_sets"]) == len(valid["ensemble"])
        for data, scores in zip(info["eval_sets"], valid["ensemble"]):
            self.initial.append((data, scores.copy()))
            scores[:] = -999


@pytest.mark.parametrize("staged,weighted", [
    (False, None), (False, "column"), (True, None), (True, "column"), (True, "vector"),
])
@pytest.mark.parametrize("eval_size", [0., .2])
def test_root_and_branches_partition_rows_and_weights(modules, monkeypatch, staged, weighted, eval_size):
    _, _, multi = modules
    monkeypatch.setattr(multi, "HistoryBasedBoostingModel", Branch)
    cls = multi.RealMDOB_staged if staged else multi.DataClusterMDOB
    model = cls(loss="mse", warm_start=True, n_branches=2)
    model.head.fit = lambda *args: None
    model._analize_root = lambda n, root: [np.arange(offset, len(root.initial[0][0]["X"]), 2)
                                          for offset in range(n)]
    x = np.arange(20, dtype=float)[:, None]
    weights = x + 20 if weighted else None
    if weighted == "vector":
        weights = weights.ravel()
    kwargs = {"eval_size": eval_size} if eval_size else {}
    if weighted:
        kwargs["sample_weight"] = weights
    model.fit(x, x + 10, **kwargs)

    root_train = model.root.initial[0][0]["X"]
    assert len(root_train) == (16 if eval_size else 20)
    for learner, expected in ((model.root, x), (model.branches[0], root_train[::2]),
                              (model.branches[1], root_train[1::2])):
        assert len(learner.initial) == (2 if eval_size else 1)
        observed = np.concatenate([data["X"] for data, _ in learner.initial])
        if eval_size:
            assert len(learner.initial[1][0]["X"]) == (4 if learner is model.root else 2)
            np.testing.assert_array_equal(np.sort(observed, axis=0), np.sort(expected, axis=0))
        else:
            np.testing.assert_array_equal(observed, expected)
        for data, scores in learner.initial:
            np.testing.assert_array_equal(data["y"], data["X"] + 10)
            if weighted:
                np.testing.assert_array_equal(data["sample_weight"], data["X"] + 20)
            else:
                assert data["sample_weight"] is None
            if learner is not model.root:
                np.testing.assert_array_equal(scores, data["X"] + 100)


@pytest.mark.parametrize("shape", [(19,), (21, 1), (20, 2), (20, 1, 1)])
def test_staged_weights_require_one_value_per_input_row(modules, monkeypatch, shape):
    _, _, multi = modules
    monkeypatch.setattr(multi, "HistoryBasedBoostingModel", Branch)
    model = multi.RealMDOB_staged(loss="mse")
    x = np.arange(20, dtype=float)[:, None]
    weights = np.ones(shape)
    with pytest.raises(ValueError, match="sample_weight"):
        model.fit_root(x, x, weights, eval_size=.2)
    model.fit_root(x, x, eval_size=.2)
    with pytest.raises(ValueError, match="sample_weight"):
        model.fit_branches(x, x, weights, eval_size=.2)


@pytest.mark.parametrize("disabled", [0, 1, [0, 1]])
def test_turnoff_branch_preserves_shared_bias(modules, disabled):
    _, _, multi = modules
    x = np.arange(12).reshape(2, 6)
    weights = np.arange(1, 13).reshape(6, 2)
    bias = np.array([1, 2])
    expected = x @ weights + bias
    for index in np.atleast_1d(disabled):
        rows = slice(index * 2, index * 2 + 2)
        expected -= x[:, rows] @ weights[rows]
    w, b = multi.turnoff_branch(weights, bias, disabled)
    np.testing.assert_array_equal(x @ w + b, expected)
    np.testing.assert_array_equal(b, [1, 2])
    np.testing.assert_array_equal(weights, np.arange(1, 13).reshape(6, 2))
    np.testing.assert_array_equal(bias, [1, 2])


@pytest.mark.parametrize("scores,expected_rounds,best", [
    ([4, 3, 2, 1], 4, 4), ([1, 2, 3, 4], 2, 1), ([4, 3, 2, 3], 4, 3),
])
def test_seq_global_rounds_and_early_stopping(modules, monkeypatch, scores, expected_rounds, best):
    _, seq, _ = modules
    path = Path(__file__).parents[1] / "py_boost" / "callbacks" / "callback.py"
    monkeypatch.setitem(sys.modules, "py_boost.utils.logging",
                        SimpleNamespace(verbosity_to_loglevel=None, set_stdout_level=None))
    spec = importlib.util.spec_from_file_location("py_boost.callbacks.callback", path)
    callbacks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(callbacks)
    model = fixed_model(seq.MDOBSeq, scores, [], 4)
    model.metric = SimpleNamespace(compare=lambda new, old: new < old)
    model.singular_thr = .5
    x = np.ones((1, 1))
    builder, info = model._create_build_info(None, x, x, x, None, 2, [], [], [])
    modes, rounds, finished = [], [], []

    def build(x, grad, hess, weight, grad_fn, threshold, mode):
        modes.append(mode)
        return Tree(1), None, x, [], []

    class Record(callbacks.Callback):
        def after_iteration(self, info):
            info["iter_score"] = [scores[len(rounds)]]
            rounds.append(info["num_iter"])
            return False

        def after_train(self, info):
            finished.append(info["num_iter"])

    builder.build_tree = build
    model.callbacks = callbacks.CallbackPipeline(Record(), callbacks.EarlyStopping(num_rounds=1))
    model._fit(builder, info)
    assert rounds == list(range(expected_rounds))
    assert modes == ["straight", "straight", "ortho", "ortho"][:expected_rounds]
    assert finished == [expected_rounds - 1]
    assert model.best_round == len(model.models) == best


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("heldout", [0, 3])
def test_branch_rows_use_root_train_even_after_root_reload(modules, monkeypatch, tmp_path, staged, warm, heldout):
    _, _, multi = modules
    x = np.arange(5, dtype=float)[:, None]
    y, weights = x + 10, x + 20
    cls = multi.RealMDOB_staged if staged else multi.DataClusterMDOB

    def fresh():
        model = cls.__new__(cls)
        model._base_model = Branch
        model.root = Branch()
        model.n_branches = 1
        model.tree_limit, model.params = 10, {}
        model.warm_start, model.save_GH_ckpt = warm, None
        model.branches = [] if staged else [Branch()]
        model.head = SimpleNamespace(fit=lambda *args: None)
        model._analize_root = lambda *args: [np.array([3, 0, 2, 1])]
        return model

    def split(indices, **kwargs):
        if len(indices) == 5:
            return np.array([3, 1, 0, 2]), np.array([4])
        return indices[indices != heldout], np.array([heldout])

    monkeypatch.setattr(multi, "train_test_split", split)
    model = fresh()
    if staged:
        path = tmp_path / "root.joblib"
        model.fit_root(x, y, weights, eval_size=.2).save_root(path)
        model = fresh().load_root(path)
        model.fit_branches(x, y, weights, eval_size=.2)
    else:
        model.fit(x, y, weights, eval_size=.2)
    root_x = x[[3, 1, 0, 2]]
    expected_train = root_x[[i for i in [3, 0, 2, 1] if i != heldout]]
    for (data, initial), expected in zip(model.branches[0].initial, (expected_train, root_x[[heldout]])):
        np.testing.assert_array_equal(data["X"], expected)
        np.testing.assert_array_equal(data["y"], expected + 10)
        np.testing.assert_array_equal(data["sample_weight"], expected + 20)
        np.testing.assert_array_equal(initial, expected + 100 if warm else np.zeros_like(expected))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_row_projection_matches_fp64_without_pairwise_matrices(modules, monkeypatch, dtype):
    mdob, _, _ = modules

    class Rows(np.ndarray):
        def __matmul__(self, other):
            raise AssertionError("projection constructed a pairwise matrix")

    def forbid_diagonal(*args):
        raise AssertionError("projection built a dense diagonal")

    monkeypatch.setattr(mdob.cp, "diag", forbid_diagonal, raising=False)
    x = np.array([[0, 0, 0], [1, 2, 3], [-2, 1, 0], [1, 1, 1]], np.float32)
    m = np.array([[1, 0, 1], [1, 3, -1], [1, 2, 1], [.25, -.5, .25]], dtype).view(Rows)
    expected_alpha = np.array([0., 4./14., 0., 0.])
    expected = np.asarray(m, np.float64) - expected_alpha[:, None] * x
    z, original, alpha = mdob.create_Z_orthogonal_to_X(x, m)
    assert original is m and z.shape == x.shape and z.dtype == np.float32
    assert alpha.shape == (len(x),) and alpha.dtype == dtype
    np.testing.assert_array_equal(z[0], m[0])
    np.testing.assert_allclose(alpha, expected_alpha, atol=0, rtol=2e-7)
    np.testing.assert_allclose(z, expected, atol=2e-7, rtol=2e-7)


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("eval_size", [0., .2])
def test_head_sees_the_same_branch_and_root_features(modules, monkeypatch, staged, warm, eval_size):
    _, _, multi = modules

    class Predictor(Branch):
        def predict(self, x):
            # Two outputs per learner, postprocessed scale, distinct root and branches.
            index = [*model.branches, model.root].index(self)
            return np.column_stack((x, x + 1.)) / 100. + .2 * (index + 1)

    monkeypatch.setattr(multi, "HistoryBasedBoostingModel", Predictor)
    cls = multi.RealMDOB_staged if staged else multi.DataClusterMDOB
    model = cls(loss="multilabel", warm_start=warm, n_branches=2)
    model._analize_root = lambda n, root: [np.arange(i, len(root.initial[0][0]["X"]), 2) for i in range(n)]
    seen = []
    model.head.fit = lambda features, labels: seen.append((features.copy(), labels.copy()))
    model.head.predict_proba = lambda features: features.copy().view(Score)
    x = np.arange(20, dtype=float)[:, None]
    y = np.column_stack((x, x + 10))
    model.fit(x, y, eval_size=eval_size)
    train = model.root.initial[0][0]["X"]
    features, labels = seen.pop()
    np.testing.assert_array_equal(labels, y[train[:, 0].astype(int)])
    expected = np.column_stack([np.column_stack((train, train + 1.)) / 100. + .2 * i for i in (1, 2, 3)])
    np.testing.assert_array_equal(model.predict(train), expected)
    np.testing.assert_array_equal(features, expected)
    np.testing.assert_array_equal(model.total_preds, expected)
    if staged:
        model.fit_branches(x, y, eval_size=eval_size)
        assert len(model.branches) == 2
        np.testing.assert_array_equal(seen.pop()[0], expected)


@pytest.mark.parametrize("eval_size,root_trees", [(0., 6), (.2, 2)])
def test_staged_empty_branch_budget_stops_before_clustering(modules, monkeypatch, eval_size, root_trees):
    _, _, multi = modules
    # Exercise the real stop rule on constant gradients, with no tree construction.
    monkeypatch.setitem(sys.modules, "py_boost.gpu.accumulation.sketches.sketch_methods",
                        SimpleNamespace(SUPPORTED_SKETCH_METHODS={"proj": object()}))
    monkeypatch.setitem(sys.modules, "py_boost.multioutput.sketching", SimpleNamespace(GradSketch=object))
    path = Path(__file__).parents[1] / "py_boost/gpu/accumulation/history_callback.py"
    spec = importlib.util.spec_from_file_location("history_callback", path)
    history = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(history)
    monkeypatch.setattr(multi, "FullGHistorySampling", history.FullGHistorySampling)

    class Counter(Branch):
        def __init__(self, ntrees, multioutput_sketch, **kwargs):
            super().__init__()
            self.limit = ntrees
            self.sketch = multioutput_sketch(**kwargs)

        def _fit(self, builder, info):
            super()._fit(builder, info)
            train = info["data"]["train"]
            train["grad"] = train["hess"] = np.ones_like(train["y"])
            self.models = []
            self.sketch.before_train(info)
            for i in range(self.limit):
                info["num_iter"] = i
                self.sketch.before_iteration(info)
                self.models.append(i)
                if self.sketch.after_iteration(info):
                    break
                if info["eval_sets"]:
                    info["iter_score"] = [1.]

    monkeypatch.setattr(multi, "HistoryBasedBoostingModel", Counter)
    model = multi.RealMDOB_staged(loss="mse", ntrees=6, n_branches=2)
    model.head.fit = lambda *args: None
    x = np.arange(20, dtype=float)[:, None]
    model.fit_root(x, x, eval_size=eval_size)
    assert len(model.root.models) == root_trees
    if not eval_size:
        model._analize_root = lambda *args: pytest.fail("ran clustering with empty branches")
        with pytest.raises(ValueError, match="tree budget"):
            model.fit_branches(x, x)
        assert model.branches == [] and model.branch_fit_times == []
    else:
        model._analize_root = lambda n, root: [np.arange(i, 16, 2) for i in range(n)]
        model.fit_branches(x, x, eval_size=eval_size)
        assert model.lengths == {"root": 2, "branches": [2, 2]}


def test_head_features_for_disabled_branch_use_same_predictions(modules, monkeypatch):
    _, _, multi = modules
    monkeypatch.setitem(sys.modules, "mlflow", ModuleType("mlflow"))
    monkeypatch.setitem(sys.modules, "experiments.constants", SimpleNamespace(DEFAULTS={}, SAMPLE_RATIO=1))
    monkeypatch.setitem(sys.modules, "experiments.core.experiment",
                        SimpleNamespace(BaseExperiment=object, ExperimentContext=object))
    monkeypatch.setitem(sys.modules, "experiments.core.metrics", SimpleNamespace(METRICS={}, ROCAUC_SCORE=None))
    path = Path(__file__).parents[1] / "experiments/runners/mdob_variants.py"
    spec = importlib.util.spec_from_file_location("mdob_variants", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    experiment = runner.MDOBStagedExperiment()
    x = np.arange(3.)[:, None]
    model = SimpleNamespace(n_classes=1, n_branches=2, branches=[Branch(), Branch()], root=Branch())
    model.root.predict = lambda rows: rows + 10.
    model.head = SimpleNamespace(weights=np.array([[1.], [2.], [3.]]), bias=np.array([4.]),
                                 _sigmoid=lambda z: z.view(Score))
    actual = experiment._predict_with_disabled_branch(model, x, 0)
    np.testing.assert_array_equal(actual, 2 * (x + 1.) / 100. + 3 * (x + 10.) + 4)
    model.branches.pop()
    with pytest.raises(ValueError, match="all branches"):
        multi.compose_head_features(model, x)


def test_projection_builder_and_mismatched_shapes(modules):
    mdob, _, _ = modules
    x = np.eye(3, dtype=np.float32)
    grad = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    actual = mdob.OrthoDepthwiseTreeBuilder().build_tree(x, grad, np.ones_like(grad))
    basis = np.linalg.svd(x, full_matrices=False)[0][:, :2]
    basis[1, 0] = basis[2, 1] = 0.
    np.testing.assert_array_equal(actual, basis)
    with pytest.raises(ValueError, match="identical shapes"):
        mdob.create_Z_orthogonal_to_X(grad, grad[:1])


class DeviceArray(Score):
    """Keep CuPy's host/device boundary for Ensemble.predict on CPU."""

    def __setitem__(self, key, value):
        if isinstance(value, np.ndarray) and value.ndim and not isinstance(value, DeviceArray):
            raise TypeError("host array used to fill a device buffer")
        super().__setitem__(key, value)


class FixedTree(Tree):
    def to_device(self):
        self.value = self.value.view(DeviceArray)

    def to_cpu(self):
        self.value = self.value.get()

    def predict(self, X, pred, leaves):
        assert isinstance(self.value, DeviceArray)
        super().predict(X, pred, leaves)


class FixedBuilder(Builder):
    def build_tree(self, x, grad, hess, weight, grad_fn, *valid):
        tree = FixedTree([.25, -.5])
        return tree, None, tree.value, None, [tree.value] * len(valid)


class FixedRounds:
    """Stop after one tree with validation, otherwise use the whole budget."""

    def __init__(self, *args):
        pass

    def before_train(self, info):
        pass

    def before_iteration(self, info):
        pass

    def after_iteration(self, info):
        return bool(info["data"]["valid"]["target"])

    def after_train(self, info):
        pass


class MeanLoss(Loss):
    def base_score(self, y):
        return y.mean(axis=0)

    def postprocess_output(self, x):
        return x

    def get_metric_from_string(self, name):
        return None


class FixedSketch(dict):
    """Picklable full-data decision for the fixed builder."""

    def make_decision(self, grad, hess):
        return None


@pytest.fixture
def refit_model(gpu_sources, monkeypatch):
    # Keep the actual build-info reset, fit loop, transfers, pickle and inference.
    stub, load, cp = gpu_sources
    cp.ndarray = DeviceArray
    cp.array = lambda *a, **kw: np.array(*a, **kw).view(DeviceArray)
    cp.asarray = lambda x: np.asarray(x).view(DeviceArray)
    cp.empty = lambda *a, **kw: np.empty(*a, **kw).view(DeviceArray)
    cp.random = np.random.RandomState(42)
    stub("py_boost.gpu.serialization", dump=None, load=None)
    stub("py_boost.quantization.base", QuantileQuantizer=None, UniformQuantizer=None, UniquantQuantizer=None)
    stub("py_boost.gpu.utils", pinned_array=None, pad_and_move=cp.asarray, validate_input=lambda *args: args)
    stub("py_boost.gpu.tree", DepthwiseTreeBuilder=FixedBuilder)
    stub("py_boost.gpu.losses", loss_alias={"mse": MeanLoss()})
    stub("py_boost.callbacks.callback", EarlyStopping=int, EvalHistory=lambda history, verbose: history,
         CallbackPipeline=FixedRounds)
    stub("py_boost.multioutput.sketching", GradSketch=object)
    stub("py_boost.multioutput.target_splitter", SingleSplitter=object, OneVsAllSplitter=object)
    stub("py_boost.sampling.bagging", BaseSampler=lambda rate, axis: rate)
    stub("py_boost.gpu.accumulation.history_callback", GradHessHistory=FixedSketch,
         FullGHistorySampling=FixedSketch, WeightedHistorySampling=FixedSketch)
    load("base")
    sys.modules["py_boost"].GradientBoosting = load("boosting").GradientBoosting
    history = load("history_boosting")
    monkeypatch.setattr(history.HistoryBasedBoostingModel, "quantize", Branch.quantize)
    multi = load("mdob_multibranch")

    def fresh(staged=True):
        cls = multi.RealMDOB_staged if staged else multi.DataClusterMDOB
        model = cls(loss="mse", warm_start=True, ntrees=4, n_branches=2)
        model._analize_root = lambda n, root: [np.arange(i, 16, n) for i in range(n)]
        model.head.n_iterations = 0  # deterministic initialization only
        return model

    return fresh


@pytest.fixture
def refit_data():
    x = np.arange(20, dtype=np.float32)[:, None]
    return x, np.column_stack((x, 2 * x))


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("predict_between", [False, True])
def test_refit_matches_fresh_model(refit_model, refit_data, staged, predict_between):
    x, y = refit_data
    model = refit_model(staged).fit(x, y, eval_size=.2)
    first = model.total_preds.copy()
    if predict_between:
        model.predict(x)
    # A reused head must not pass just because initialization uses the same seed.
    model.head.weights.fill(0.)
    model.fit(x, 2 * y, eval_size=.2)
    reference = refit_model(staged).fit(x, 2 * y, eval_size=.2)
    assert model.lengths == {"root": 1, "branches": [1, 1]}
    assert not np.array_equal(first, reference.total_preds)
    np.testing.assert_array_equal(model.total_preds, reference.total_preds)
    np.testing.assert_array_equal(model.predict(x), reference.predict(x))


def assert_root_only(model, x):
    with pytest.raises(ValueError, match="branches.*head"):
        model.predict(x)
    assert not model.branches and not model.branch_fit_times
    assert model.total_preds is None and model.train_y is None
    assert model.head.weights is None and model.head.bias is None


def test_root_snapshot_excludes_transient_training_state(refit_model, refit_data, tmp_path):
    import joblib

    x, y = refit_data
    model = refit_model().fit_root(x, y, eval_size=.2)
    info = model.root_build_info
    info["mempool"] = lambda: None  # Like a CUDA pool, this cannot be pickled.
    expected = info["data"]["train"]["ensemble"].copy()
    path = tmp_path / "root.joblib"
    model.save_root(path)
    assert model.root_build_info is info and "mempool" in info
    saved = joblib.load(path)["root_build_info"]
    assert set(saved) == {"data"}
    assert set(saved["data"]) == {"train"}
    assert set(saved["data"]["train"]) == {"ensemble"}
    np.testing.assert_array_equal(saved["data"]["train"]["ensemble"], expected)
    restored = refit_model().load_root(path)
    assert_root_only(restored, x)
    restored.fit_branches(x, y, eval_size=.2)
    np.testing.assert_array_equal(restored.predict(x), refit_model().fit(x, y, eval_size=.2).predict(x))


@pytest.mark.parametrize("reload_root", [False, True])
def test_replacing_root_requires_new_branches_and_head(refit_model, refit_data, tmp_path, reload_root):
    x, y = refit_data
    model = refit_model().fit(x, y, eval_size=.2)
    first = model.predict(x)
    if reload_root:
        path = tmp_path / "replacement.joblib"
        refit_model().fit_root(x, 2 * y, eval_size=.2).save_root(path)
        model.load_root(path)
    else:
        model.root.to_cpu()  # Isolate root invalidation from the transfer bug.
        model.fit_root(x, 2 * y, eval_size=.2)
    assert_root_only(model, x)
    model.fit_branches(x, 2 * y, eval_size=.2)
    reference = refit_model().fit(x, 2 * y, eval_size=.2)
    assert not np.array_equal(first, reference.predict(x))
    np.testing.assert_array_equal(model.predict(x), reference.predict(x))


@pytest.mark.parametrize("serialize", [False, True])
def test_budget_failure_after_success_cannot_mix_generations(refit_model, refit_data, serialize):
    x, y = refit_data
    model = refit_model().fit(x, y, eval_size=.2)
    if serialize:
        pickle.dumps(model.root)  # Ensemble.__getstate__ moves the root to CPU.
    with pytest.raises(ValueError, match="tree budget"):
        model.fit(x, 2 * y, eval_size=0.)
    assert len(model.root.models) == 4
    assert_root_only(model, x)


@pytest.mark.parametrize("staged", [False, True])
def test_interrupted_head_fit_blocks_prediction(refit_model, refit_data, monkeypatch, staged):
    x, y = refit_data
    model = refit_model(staged).fit(x, y, eval_size=.2)
    # Reach the head even when testing a revision with the transfer bug.
    for learner in [model.root, *model.branches]:
        learner.to_cpu()
    initialize = model.head.fit

    def interrupt(*args):
        initialize(*args)
        raise RuntimeError("interrupted after weight initialization")

    with monkeypatch.context() as patch:
        patch.setattr(model.head, "fit", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            model.fit(x, 2 * y, eval_size=.2)
    with pytest.raises(ValueError, match="branches.*head"):
        model.predict(x)
    assert model.head.weights is None and model.head.bias is None
    model.fit(x, 2 * y, eval_size=.2)
    reference = refit_model(staged).fit(x, 2 * y, eval_size=.2)
    np.testing.assert_array_equal(model.predict(x), reference.predict(x))


def test_refit_with_missing_cluster_cannot_reuse_an_old_branch(refit_model, refit_data):
    x, y = refit_data
    model = refit_model(staged=False).fit(x, y, eval_size=.2)
    for learner in [model.root, *model.branches]:
        learner.to_cpu()
    model._analize_root = lambda n, root: [np.arange(16)]
    with pytest.raises(ValueError, match="Expected one group per branch"):
        model.fit(x, 2 * y, eval_size=.2)
    with pytest.raises(ValueError, match="branches.*head"):
        model.predict(x)


@pytest.mark.parametrize("batch_size", [None, 32])
def test_head_initialization_preserves_batch_size_and_resets_history(refit_model, batch_size):
    head = refit_model().head
    head.batch_size = batch_size
    head.loss_history.append(1.)
    head.fit(np.zeros((8, 6)), np.zeros((8, 2)))
    assert head.batch_size == batch_size
    assert head.loss_history == []


@pytest.mark.parametrize("old_model", [False, True])
def test_new_root_after_loading_an_older_snapshot(refit_model, refit_data, tmp_path, old_model):
    x, y = refit_data
    source = refit_model().fit_root(x, y, eval_size=.2)
    for name in ("full_leaf_values", "deterministic_leaf_values",
                 "deterministic_histogram", "deterministic_histogram_layout"):
        del source.root.params[name]
    path = tmp_path / "old-root.joblib"
    source.save_root(path)

    model = refit_model().load_root(path)
    if old_model:
        for key in ("sketch_method", "sketch_outputs", "sketch_params"):
            del model.params[key]
    model.fit_root(x, 2 * y, eval_size=.2)
    assert model.root.params["full_leaf_values"] is True
    assert model.root.params["multioutput_sketch"]["sketch_method"] == ("svd" if old_model else "proj")
    assert_root_only(model, x)
    model.fit_branches(x, 2 * y, eval_size=.2)
    reference = refit_model().fit(x, 2 * y, eval_size=.2)
    np.testing.assert_array_equal(model.predict(x), reference.predict(x))
