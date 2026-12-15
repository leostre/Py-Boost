"""Check the MDOB interfaces shared with the research stack, without fitting."""
import pytest


def test_dataset_sizes_and_cv_remain_distinct():
    from experiments.core.cv import FOLDS, SKLEARN_FOLDS
    from experiments.data.load_data import (
        DATASETS, SPECIAL_LOADERS, load_delicious, load_delicious_topk,
    )

    assert FOLDS.n_splits == SKLEARN_FOLDS.n_splits == 5
    for name, loader in (("delicious", load_delicious), ("delicious_top200", load_delicious_topk)):
        assert SPECIAL_LOADERS[name]["loader"] is DATASETS[name]["method"] is loader
    assert SPECIAL_LOADERS["delicious"]["n_classes"] == 983


def test_experiment_defaults_are_scoped():
    pytest.importorskip("cupy")
    from experiments.core.experiment import BaseExperiment
    from experiments.runners.mdob_variants import MDOBExperiment

    for experiment, n in [(BaseExperiment, 5), (MDOBExperiment, 3)]:
        for cv in (experiment.multilabel_cv, experiment.single_label_cv):
            assert cv.n_splits == n
            assert cv.shuffle and cv.random_state == 42


@pytest.mark.parametrize("name", ["DataClusterMDOB", "RealMDOB_staged"])
def test_public_constructor_routes_sketch_options(name):
    pytest.importorskip("cupy")
    import py_boost.gpu as gpu
    from experiments import models

    factory = getattr(gpu, name)
    assert models.PreparedDataClusterMDOB.func is gpu.DataClusterMDOB
    assert models.PreparedRealMDOBStaged.func is gpu.RealMDOB_staged
    model = factory(loss="multilabel", sketch_method="topk", sketch_outputs=3,
                    sketch_params={"tau": 0.017})
    for base in [model.root, *model.branches]:
        sketch = base.params["multioutput_sketch"]
        assert (sketch.sketch_method, sketch.sketch_outputs, sketch.tau) == ("topk", 3, 0.017)


def test_full_gradient_history_respects_warmup_and_volatility():
    cp = pytest.importorskip("cupy")
    if not cp.is_available():
        pytest.skip("CUDA device required")
    from py_boost.gpu.accumulation.history_callback import FullGHistorySampling

    sketch = FullGHistorySampling(subsample=1.0, sketch_outputs=2, smoothing_alpha=0.8)
    sketch.before_train({})
    g = cp.arange(1, 37, dtype=cp.float32).reshape(12, 3) / 40
    enabled = []
    for i, scale in enumerate((1, 1, 1, 2, 2, 2)):
        train = {"grad": scale * g, "hess": cp.ones_like(g)}
        sketch.before_iteration({"num_iter": i, "data": {"train": train}})
        enabled.append(sketch.make_decision(train["grad"], train["hess"]) is not None)
    assert enabled == [False, True, True, False, True, True]
    cp.testing.assert_allclose(sketch.full_grad_hist, (2 - 0.8 ** 3) * g, rtol=1e-6)
    sketch.after_train({})
