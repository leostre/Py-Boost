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
