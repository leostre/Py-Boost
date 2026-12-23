import json
import sys

import numpy as np
import pytest

from experiments import feature_sampling_benchmark as benchmark


def test_full_training_cli_plan(monkeypatch, capsys):
    from experiments.benchmark_helena import main
    monkeypatch.setattr(sys, "argv", ["benchmark", "--scenario", benchmark.SCENARIO, "--dry-plan"])
    main()
    plan = json.loads(capsys.readouterr().out)
    assert len(plan) == 84
    for first, second in zip(plan[::2], plan[1::2]):
        assert first["profiled"] != second["profiled"]
        assert {**first, "profiled": second["profiled"]} == second
        config = first["parameters"]
        assert (config["ntrees"], config["es"], config["lr"]) == (20_000, 500, .015)
        assert config["subsample"] == config["colsample"] == .5
        assert config["sketch_method"] is None
        assert config["max_depth"] == {"helena": 6, "otto": 10}[first["dataset"]]
        assert first["fold"] == 0 and first["split_seed"] == 42


def test_fold_zero_matches_article():
    from sklearn.model_selection import KFold, train_test_split
    train, val, test = benchmark.fold_zero(1000)
    dev, held_out = train_test_split(np.arange(1000), test_size=.2, random_state=42)
    a, b = next(KFold(5, random_state=42, shuffle=True).split(dev))
    for actual, expected in zip((train, val, test), (dev[a], dev[b], held_out)):
        np.testing.assert_array_equal(actual, expected)
    assert len(np.unique(np.concatenate([train, val, test]))) == 1000


def test_actual_early_stop_and_row_pairing_gpu():
    if not benchmark.cp.cuda.is_available():
        pytest.skip("CUDA device required")
    x = np.random.default_rng(42).normal(size=(160, 9)).astype(np.float32)
    y = np.arange(len(x), dtype=np.int32) % 3
    indices = benchmark.fold_zero(len(x))
    runs = []
    for case, profile in [('uniform', False), ('topk_correlation_on_selection', True)]:
        config = benchmark.settings(benchmark.Run("otto", 42, case, profile))
        # A zero learning rate gives an exactly flat validation trajectory.
        config.update(lr=0, min_data_in_leaf=2, max_depth=2)
        runs.append(benchmark.fit_and_measure(config, x, y, indices, profile))
    for result in runs:
        assert result["rounds_executed"] == 501 and result["best_round"] == 1
        assert result["stop_reason"] == "early_stopping"
        assert len(result["validation_log_loss"]) == 501
        assert len(result["splits_per_retained_tree"]) == 1
        assert result["test_log_loss"] == pytest.approx(np.log(3), rel=1e-5)
    assert runs[0]["row_checksums"] == runs[1]["row_checksums"]
    assert len(runs[1]["stage_profile"]["rounds"]) == 501
