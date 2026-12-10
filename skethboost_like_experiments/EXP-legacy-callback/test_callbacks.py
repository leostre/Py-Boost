"""Small fixed-trajectory check for the switch in denominator and weight timing."""

import pytest

cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("CUDA device required", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("CUDA runtime unavailable", allow_module_level=True)

from py_boost.gpu.accumulation.history_modes import SignedHistory, UnsignedHistory
from py_boost.gpu.accumulation.history_callback import WeightedHistorySampling
from py_boost.gpu.history_boosting import HistoryBasedBoostingModel


@pytest.mark.parametrize("callback", [WeightedHistorySampling, UnsignedHistory, SignedHistory])
def test_three_rounds_and_fit_reset(callback):
    sketch = callback(sketch_method="topk", smoothing_alpha=0.5,
                      stabilization_threshold=1.0, eps=0.25)
    for _ in range(2):
        sketch.before_train({})
        for iteration, norm in enumerate((8.0, 10.0, 9.0)):
            gradient = cp.asarray([[norm]])
            train = {"grad": gradient, "hess": gradient / 2}
            sketch.before_iteration({"num_iter": iteration, "data": {"train": train}})
        trace = sketch.scheduler_trace
        expected = [None, 2 / 4.25, 1 / 7.25] if callback is WeightedHistorySampling else [
            None, 2 / 0.25, 1 / 1.25]
        assert trace[0]["scheduler_signal"] is None
        assert [r["scheduler_signal"] for r in trace[1:]] == pytest.approx(expected[1:])
        assert [r["stable_regime"] for r in trace] == [
            False, callback is WeightedHistorySampling, True]
        expected_reference = 0 if callback is SignedHistory else 7
        assert float(sketch.reference_grad_history[0]) == expected_reference
        assert float(sketch.reference_hess_history[0]) == expected_reference / 2


@pytest.mark.parametrize(("mode", "callback"), [("unsigned", UnsignedHistory), ("signed", SignedHistory)])
def test_model_dispatch(mode, callback):
    model = HistoryBasedBoostingModel(loss="crossentropy", scheduler_modes=mode, sketch_method="topk")
    assert type(model.params["multioutput_sketch"]) is callback
    assert model.params["scheduler_modes"] == mode
