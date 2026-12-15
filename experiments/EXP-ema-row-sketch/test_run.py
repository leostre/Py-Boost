"""Verify pair routing and diagnostics without a GPU."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest


RUN = run_path(str(Path(__file__).with_name("run.py")))


@pytest.mark.parametrize("allowed", [False, True])
@pytest.mark.parametrize("trajectory", ["ema", "full"])
def test_pair_uses_one_state_and_returns_trajectory_update(trajectory, allowed):
    calls = []
    recorded = []
    grad = np.array([[3.0], [-1.0]])
    hess = np.ones_like(grad)
    ensemble = np.zeros_like(grad)
    lr = 0.5
    split_update = -lr * grad / 2
    full_update = np.full_like(grad, -lr * grad.sum() / 3)
    decision = SimpleNamespace(row_indices=np.array([0]), output_indices=np.array([0]))
    apply_sketch = trajectory == "ema" and allowed
    volatility = 0.5 if allowed else 1.5

    class Builder:
        params = {"lambda_l2": 1.0, "lr": lr}

        def build_tree(self, features, g, h, sample_weight, grad_fn, *validation):
            assert g is grad and h is hess
            assert not ensemble.any()
            name = "full" if self.multioutput_sketch is None else "sketch"
            if name == "sketch":
                assert self.multioutput_sketch.make_decision(g, h) is decision
                self.multioutput_sketch.record_split_diagnostics(0, 0, [{"regret": 0.4}])
            calls.append((name, validation))
            return name, None, split_update if name == "sketch" else full_update

    class History:
        stabilization_threshold = 1.0
        scheduler_trace = [{
            "iteration": 2,
            "scheduler_signal": volatility,
            "stable_regime": allowed,
        }]

        def make_decision(self, g, h):
            assert apply_sketch
            return decision

        def make_shadow_decision(self, g, h):
            assert not apply_sketch
            return decision

    def summarize(records):
        assert records == [{"regret": 0.4}]
        return SimpleNamespace(weighted_quantile=0.4, maximum=0.4, spurious_split_count=0)

    loss_at = lambda raw: float(np.square(raw - 1).mean())
    builder = RUN["PairedTreeBuilder"](
        Builder(), History(), {"ensemble": ensemble}, loss_at, summarize, np, recorded.append,
        trajectory=trajectory,
    )
    result = builder(None, grad, hess, None, None, "validation")
    applied, shadow = ("sketch", "full") if apply_sketch else ("full", "sketch")
    assert result[0] == applied
    assert calls == [(applied, ("validation",)), (shadow, ())]
    assert len(recorded) == 1
    row = recorded[0]
    assert row["applied_tree"] == applied and row["sketch_rows"] == 1
    assert row["sketch_allowed"] is allowed
    assert row["volatility"] == volatility
    assert row["scheduler_reason"] == "threshold_evaluated"
    assert row["loss_decrease_sketch"] == pytest.approx(loss_at(ensemble) - loss_at(split_update))
    assert row["loss_decrease_full"] == pytest.approx(loss_at(ensemble) - loss_at(full_update))
    assert row["tree_gain_sketch"] == pytest.approx((5 - 4 / 3) / 2)
    assert row["tree_gain_full"] == pytest.approx(0)
    assert row["split_regret"] == 0.4
    assert not ensemble.any()


def test_summary_groups_by_ema_even_when_all_updates_are_full():
    rows = [
        {"scheduler_reason": reason, "applied_tree": "full", "sketch_allowed": allowed,
         "loss_decrease_full": 0.03,
         "loss_decrease_sketch": decrease}
        for reason, allowed, decrease in (
            ("warmup_or_missing_observation", False, 0.01),
            ("threshold_evaluated", False, 0.025),
            ("threshold_evaluated", True, 0.035),
        )
    ]
    summary = RUN["summarize_rows"](rows)
    assert summary["coverage"] == 0.5 and summary["both_states_observed"]
    assert summary["applied_tree_counts"] == {"full": 3, "sketch": 0}
    assert summary["stages"][0]["counts"] == {"full": 1, "sketch": 1}
    assert summary["states"]["full"]["median"] == pytest.approx(0.005)
    assert summary["states"]["sketch"]["median"] == pytest.approx(-0.005)
    assert summary["states"]["warmup_or_missing"]["count"] == 1


@pytest.mark.parametrize("mode", ["unsigned", "signed"])
def test_plan_selects_legacy_history_mode(mode):
    plan = RUN["make_plan"]("helena", mode, RUN["DATA_DIR"])
    assert plan["trajectory"] == "ema"
    full_plan = RUN["make_plan"]("helena", mode, RUN["DATA_DIR"], trajectory="full")
    assert full_plan == {**plan, "trajectory": "full"}
    assert plan["model"]["scheduler_modes"] == mode
    assert plan["model"]["stabilization_threshold"] == 1.0
    assert plan["model"]["smoothing_alpha"] == 0.9


def test_default_preview_reads_four_verified_plans_without_cuda(tmp_path):
    import json
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-S", str(Path(__file__).with_name("run.py"))],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    plans = json.loads(result.stdout)
    assert len(plans) == 4
    assert {(p["dataset"], p["model"]["scheduler_modes"]) for p in plans} == {
        (dataset, mode) for dataset in ("helena", "otto") for mode in ("unsigned", "signed")
    }
    for p in plans:
        model = p["model"]
        expected = (6, 10.0, 1, 100) if p["dataset"] == "helena" else (8, 1.0, 1, 9)
        assert tuple(model[k] for k in ("max_depth", "lambda_l2", "min_data_in_leaf", "sketch_outputs")) == expected
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("defect", ["parameter", "manifest", "missing"])
def test_baseline_changes_are_detected_before_plan_creation(tmp_path, monkeypatch, defect):
    import hashlib
    import json
    import shutil

    folder = tmp_path / "review"
    shutil.copytree(RUN["BASELINE"], folder)
    summary = folder / "helena/summary.json"
    manifest = folder / "SHA256SUMS"
    old_hash = hashlib.sha256(summary.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    data = json.loads(summary.read_bytes())
    if defect == "missing":
        del data["selected_params"]["max_depth"]
    else:
        data["selected_params"]["max_depth"] = 99
    summary.write_bytes(json.dumps(data).encode())
    if defect != "parameter":
        new_hash = hashlib.sha256(summary.read_bytes()).hexdigest()
        manifest.write_bytes(manifest.read_bytes().replace(old_hash.encode(), new_hash.encode()))
    make_plan = RUN["make_plan"]
    monkeypatch.setitem(make_plan.__globals__, "ROOT", tmp_path)
    monkeypatch.setitem(make_plan.__globals__, "BASELINE", folder)
    with pytest.raises(ValueError, match="SHA-256"):
        make_plan("helena", "unsigned", RUN["DATA_DIR"])
