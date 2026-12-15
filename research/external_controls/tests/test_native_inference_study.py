"""Exercise the pre-timing request boundary without CUDA, models or clocks."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("batch", [1, 37, 38])
def test_native_checks_keep_prefix_and_send_missing_row_before_warmup(tmp_path, monkeypatch, batch):
    if sys.platform == "win32":
        monkeypatch.setitem(sys.modules, "resource", SimpleNamespace())
    import native_inference_study as study
    import packed_serving_gpu
    import unified_serving_gpu

    features = np.arange(120, dtype=np.float32).reshape(40, 3)
    original = features.copy()
    requests = {backend: [] for backend in ("legacy", "packed", "native")}
    references = []
    warmups = []

    def raw(x):
        references.append(x.copy())
        return np.zeros((len(x), 2))

    class Device:
        blocks = [None]

        def __init__(self, backend):
            self.backend = backend

        def buffers(self, n):
            return ()

        def device(self, x, *buffers):
            warmups.append(self.backend)
            np.testing.assert_array_equal(x, original[:batch])

        launch_into = device

        def request(self, x):
            assert x.dtype == np.float32 and x.ndim == 2 and x.flags.c_contiguous
            if warmups:
                np.testing.assert_array_equal(x, original[:batch])
            else:
                requests[self.backend].append(x.copy())
            return np.full((len(x), 2), .5), np.ones((len(x), 2), bool)

    pool = SimpleNamespace(set_limit=lambda **kw: None, free_all_blocks=lambda: None)
    stream = SimpleNamespace(synchronize=lambda: None)
    cp = SimpleNamespace(asarray=np.asarray, empty=np.empty, float64=np.float64,
                         get_default_memory_pool=lambda: pool, cuda=SimpleNamespace(get_current_stream=lambda: stream))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(study, "check_native_environment", lambda cfg: {})
    monkeypatch.setattr(study, "original_classes", lambda: [None] * 3 + [{"commit": "pin"}])
    monkeypatch.setattr(study.subprocess, "check_output", lambda *a, **kw: "1, 0")
    monkeypatch.setattr(study, "data_before_test", lambda record: dict(dev_x=features))
    monkeypatch.setattr(study, "digest", lambda path: "hash")
    monkeypatch.setattr(study, "load_protected", lambda path: SimpleNamespace(bias=[0., 0.], raw=raw))
    monkeypatch.setattr(study, "OriginalGpu", lambda *a: Device("native"))
    monkeypatch.setattr(study, "legacy_device", lambda device, x, *a: device.device(x))
    monkeypatch.setattr(packed_serving_gpu, "PackedGpu", lambda *a: Device("packed"))
    monkeypatch.setattr(unified_serving_gpu, "BlockGpu", lambda *a: Device("legacy"))

    control = dict(temperature=1., shifts=[0., 0.])
    model = dict(artifact="toy", sha256="hash", assessment=dict(refit_control=control, quality=dict(f1_macro=.5)))
    entry = dict(roles=["full200"], dataset="toy", record={}, uid="toy", model=model,
                 plans=[dict(batch=batch, groups=1, layout="aos")])
    monkeypatch.setattr(study, "locked", lambda *a: dict(entries=[entry]))
    spec = dict(tuning=dict(path="seal", sha256="hash"), source_commit="pin", own_pool_limit_bytes=1,
                minimum_free_gpu_bytes=1, roles=["full200"], batches=[batch], seed=0, warmup=1, sessions=0)
    study.run(dict(native_inference=spec), tmp_path)

    prefix = original[:min(37, batch)]
    missing = prefix[-1:].copy()
    missing[0, 0] = np.nan
    np.testing.assert_array_equal(features, original)
    assert sorted(warmups) == sorted(requests)
    for calls in [references, *requests.values()]:
        assert len(calls) == 2
        np.testing.assert_array_equal(calls[0], prefix)
        np.testing.assert_array_equal(calls[1], missing)
    checks = json.loads((tmp_path / "report.json").read_text())["checks"]
    assert len(checks) == 3
    assert all(c["prefix_rows"] == len(prefix) and c["nan_rows"] == 1 for c in checks)


@pytest.mark.parametrize("damage", ["prefix", "missing", "shape"])
def test_each_request_is_checked_even_for_batch_one(monkeypatch, damage):
    if sys.platform == "win32":
        monkeypatch.setitem(sys.modules, "resource", SimpleNamespace())
    from native_inference_study import _check_requests

    def request(x):
        p = np.full((1, 2), .5)
        if damage == "shape":
            p = p[:, :1]
        elif np.isnan(x[0, 0]) == (damage == "missing"):
            p[0, 0] = .8
        return p, np.ones((1, 2), bool)

    model = SimpleNamespace(raw=lambda x: np.zeros((1, 2)))
    devices = {k + ":ab": SimpleNamespace(request=request) for k in ("legacy", "packed")}
    with pytest.raises(ValueError, match="shape" if damage == "shape" else "probability error"):
        list(_check_requests(model, np.ones((1, 3), np.float32), 1., [0., 0.], devices, "toy", "ab"))
