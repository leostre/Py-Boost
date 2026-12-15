"""External CUDA buffers must be checked before either writing or launching."""
import numpy as np
import pytest
from scipy.special import expit, softmax

from packed_preflight import fixture
from packed_serving_gpu import PackedGpu

cp = pytest.importorskip("cupy")
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("CUDA required", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip("CUDA unavailable", allow_module_level=True)


@pytest.fixture(params=["packed", "quant", "fast", "mixed"])
def implementation(request):
    return request.param


def build(implementation, task):
    model, x, shifts = fixture(6, task=task)
    x = x[:4]
    if implementation == "packed":
        return PackedGpu(model, 1., shifts), cp.asarray(x), model.raw(x), shifts
    from six_quant_core import prepare_quant
    from six_quant_gpu import QuantPackedGpu
    from six_mixed_quant import MixedGpu, prepare_mixed
    from fast_quant_gpu import FastQuantPackedGpu
    if implementation == "mixed":
        snapshot = prepare_mixed(model, shifts, "int8-ab_only")
        device = MixedGpu(snapshot)
    else:
        snapshot = prepare_quant(model, shifts, "int8")
        device = (QuantPackedGpu if implementation == "quant" else FastQuantPackedGpu)(snapshot)
    return device, cp.asarray(x), snapshot.raw(x), shifts


@pytest.mark.parametrize("task", ["multilabel", "multiclass"])
def test_correct_outputs_and_empty_batches(implementation, task):
    device, x, scores, shifts = build(implementation, task)
    out, ml, mc = device.buffers(len(x))
    for raw in (True, False):
        assert device.launch_into(x, out, ml, mc, raw=raw) is out
        if raw:
            if implementation == "packed":
                assert np.max(np.abs(out.get() - scores)) < 1e-10
            else:
                np.testing.assert_allclose(out.get(), scores, atol=1e-8, rtol=1e-10)
        else:
            prob = expit(scores) if task == "multilabel" else softmax(scores, axis=1)
            np.testing.assert_allclose(out.get(), np.clip(prob, 1e-7, 1-1e-7), atol=1e-12, rtol=1e-12)
            if task == "multilabel":
                np.testing.assert_array_equal(ml.get(), scores >= shifts)
            else:
                assert mc.flags.f_contiguous and mc.flags.c_contiguous
                np.testing.assert_array_equal(mc.get(), (scores - shifts).argmax(1))
        assert device.launch_into(x[:0], *device.buffers(0), raw=raw).size == 0


@pytest.mark.parametrize("task", ["multilabel", "multiclass"])
def test_bad_arrays_rejected_before_kernel(implementation, task, monkeypatch):
    device, x, _, _ = build(implementation, task)
    out, ml, mc = device.buffers(4)
    for array in (out, ml, mc):
        array.fill(17)
    # No raw pointer from a deliberately malformed array may reach CUDA.
    def forbidden(*args, **kwargs):
        pytest.fail("launched with an invalid buffer")
    monkeypatch.setattr(device, "kernel", forbidden)
    bad = [(1, cp.asfortranarray(out)), (1, cp.empty((4, 12))[:, ::2]),
           (1, out.astype(cp.float32)), (1, out[:3]), (0, x.get()),
           (0, cp.empty((8, 1), dtype=cp.float32)[::2]), (0, x.astype(cp.float64))]
    if task == "multilabel":
        bad.extend([(2, cp.asfortranarray(ml)), (2, ml[:3]), (2, ml.astype(cp.int32))])
    else:
        bad.extend([(3, cp.empty(8, cp.int32)[::2]), (3, mc[:3]), (3, mc.astype(cp.int64))])
    for index, value in bad:
        args = [x, out, ml, mc]
        args[index] = value
        if index:
            value.fill(17)
        with pytest.raises(ValueError):
            device.launch_into(*args)
        if index:
            assert bool(cp.all(value == 17))
        assert all(bool(cp.all(a == 17)) for a in (out, ml, mc))
    # Simulate another active device even on single-device CI.
    with monkeypatch.context() as patch:
        patch.setattr(cp.cuda.runtime, "getDevice", lambda: x.device.id + 1)
        with pytest.raises(ValueError):
            device.launch_into(x, out, ml, mc, raw=True)


def test_fortran_labels_not_written(implementation):
    device, x, _, _ = build(implementation, "multilabel")
    out, ml, mc = device.buffers(4)
    ml = cp.full(ml.shape, 17, dtype=cp.uint8, order="F")
    with pytest.raises(ValueError):
        device.launch_into(x, out, ml, mc)
    assert bool(cp.all(ml == 17))


def test_gather_rejects_strided_labels_before_initializing_output():
    from six_gather_gpu import GatherGemmGpu
    device = GatherGemmGpu.__new__(GatherGemmGpu)
    device.task, device.outputs, device.features = "multilabel", 6, 1
    device.bias = cp.zeros(6, dtype=cp.float32)
    out = cp.full((4, 6), 17., dtype=cp.float64)
    with pytest.raises(ValueError, match="multilabel"):
        device.launch_into(cp.ones((4, 1), dtype=cp.float32), out,
                           cp.empty((4, 12), dtype=cp.uint8)[:, ::2], cp.empty(0, dtype=cp.int32))
    assert bool(cp.all(out == 17))


def test_fortran_probabilities_not_written(implementation):
    device, x, _, _ = build(implementation, "multilabel")
    out, ml, mc = device.buffers(4)
    out = cp.full(out.shape, 17., dtype=cp.float64, order="F")
    with pytest.raises(ValueError):
        device.launch_into(x, out, ml, mc)
    assert bool(cp.all(out == 17))
