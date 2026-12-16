"""The launch mode must be unambiguous before any device or buffer access."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


class AmbiguousMode:
    # Even objects masquerading as bool must not get to choose two modes.
    __class__ = bool

    def __bool__(self):
        pytest.fail("raw was coerced to bool")

    def __int__(self):
        pytest.fail("raw was coerced to int")


@pytest.fixture(params=["packed", "nvforest", "quant", "fast", "mixed", "gather"])
def device(request, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "nvforest_control"))
    monkeypatch.syspath_prepend(str(root / "external_controls"))
    from fast_quant_gpu import FastQuantPackedGpu
    from nvf_packed_gpu import PackedGpu as NvPackedGpu
    from packed_serving_gpu import PackedGpu
    from six_gather_gpu import GatherGemmGpu
    from six_quant_gpu import QuantPackedGpu

    if request.param == "mixed":
        from packed_preflight import fixture
        from six_mixed_quant import MixedGpu, prepare_mixed

        # MixedGpu installs a per-instance launch wrapper in its constructor.
        model, _, shifts = fixture(6)
        fake = SimpleNamespace(array=np.array, RawKernel=lambda *a, **kw: None)
        monkeypatch.setitem(sys.modules, "cupy", fake)
        obj = MixedGpu(prepare_mixed(model, shifts, "int8-ab_only"))
    else:
        cls = dict(packed=PackedGpu, nvforest=NvPackedGpu, quant=QuantPackedGpu,
                   fast=FastQuantPackedGpu, gather=GatherGemmGpu)[request.param]
        obj = object.__new__(cls)
    monkeypatch.setitem(sys.modules, "cupy", None)
    return obj


@pytest.mark.parametrize("raw", [0.5, 0, 1, None, "False", np.int32(1), np.array(True), AmbiguousMode()])
def test_invalid_raw_rejected_before_buffers(device, raw):
    with pytest.raises(TypeError, match="raw"):
        device.launch_into(None, None, None, None, raw=raw)
