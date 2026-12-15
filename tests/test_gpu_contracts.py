"""Constructor compatibility, sampling validation and optional CUDA imports."""

import inspect
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


OPTIONS = dict(
    full_leaf_values=True,
    deterministic_leaf_values=True,
    deterministic_histogram=True,
    deterministic_histogram_layout="perf1",
)


def test_boosting_positional_arguments_before_leaf_options():
    from py_boost.gpu.boosting import GradientBoosting

    tail = dict(quantization="Uniform", quant_sample=71, max_bin=12, min_data_in_bin=4,
                es=9, seed=51, verbose=6, callbacks=[], debug=True)
    args = ("mse", None, 10, .1, 0, 1, 2, 4, 3, 1., 1., "Single", None, True, *tail.values())
    model = GradientBoosting(*args, **OPTIONS)
    for key, value in {**tail, **OPTIONS}.items():
        assert model.params[key] == value
    with pytest.raises(TypeError):
        GradientBoosting(*args, True)


def test_tree_positional_gradient_steps_before_leaf_options():
    from py_boost.gpu.tree import DepthwiseTreeBuilder

    args = ([], True, None, None, None, None, 7)
    builder = DepthwiseTreeBuilder(*args, **OPTIONS)
    assert builder.gd_steps == 7
    assert builder.full_leaf_values and builder.deterministic_leaf_values
    assert builder.params["deterministic_histogram"]
    assert builder.params["deterministic_histogram_layout"] == "perf1"
    with pytest.raises(TypeError):
        DepthwiseTreeBuilder(*args, True)


def test_leaf_and_determinism_options_are_keyword_only():
    from py_boost.gpu.boosting import GradientBoosting
    from py_boost.gpu.tree import DepthwiseTreeBuilder

    for constructor in (GradientBoosting, DepthwiseTreeBuilder):
        params = inspect.signature(constructor).parameters
        for key in OPTIONS:
            assert params[key].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("tau", [np.nan, np.inf, -np.inf, -1.])
def test_marginals_reject_invalid_tau(tau):
    from py_boost.multioutput.sketch_decision import marginal_probabilities

    with pytest.raises(ValueError, match="tau"):
        marginal_probabilities(np.ones((2, 2)), tau)


@pytest.mark.parametrize("tau", [np.nan, np.inf, -np.inf, -1.])
def test_history_rejects_invalid_tau_before_sampling(tau):
    pytest.importorskip("cupy")
    from py_boost.gpu.accumulation.history_callback import GradHessHistory

    for config in (dict(tau=tau), dict(sketch_params=dict(tau=tau))):
        with pytest.raises(ValueError, match="tau"):
            GradHessHistory(**config)


def test_top_k_without_cupy_or_nvidia_smi():
    script = """
import sys
from unittest.mock import patch
sys.modules["cupy"] = None
with patch("subprocess.check_output", side_effect=FileNotFoundError):
    import py_boost
    from py_boost.gpu import utils
assert not py_boost.CUDA_FOUND and not utils.CUDA_FOUND
assert utils.feature_local_top_k_kernel is None
assert utils.feature_list_merge_top_k_kernel is None
for extract in (utils._fused_hierarchical_top_k_split_candidate_arrays,
                utils._fused_merge_top_k_split_candidate_arrays):
    try:
        extract(None, None, 1)
    except RuntimeError as error:
        assert "CuPy" in str(error)
    else:
        raise AssertionError("Expected an unavailable GPU error")
"""
    subprocess.run([sys.executable, "-B", "-c", script],
                   cwd=Path(__file__).parents[1], check=True)
