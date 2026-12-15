"""Tests for experiment diagnostic aggregation."""

import csv
import json
import sys
from pathlib import Path
from itertools import permutations
from types import SimpleNamespace

import pytest

from experiments.aggregate_benchmark_reports import load_records, save_combined_bundle
from experiments.diagnostic_results import (
    add_baseline_ratios,
    add_grouped_baseline_ratios,
    aggregate_records,
    summarize_history,
)


def test_history_summary_reports_activation_budget_and_unique_indices():
    sketch = SimpleNamespace(
        scheduler_trace=[
            {"iteration": 1, "volatility": None, "stable_regime": False},
            {"iteration": 2, "volatility": 0.2, "stable_regime": True},
        ],
        decision_trace=[
            {
                "iteration": 2,
                "rows": 50,
                "outputs": 10,
                "unique_rows": 50,
                "unique_outputs": 10,
            }
        ],
        split_diagnostics_trace=[
            {
                "iteration": 2,
                "regret": 0.1,
                "full_best_gain": 10.0,
                "same_split": False,
                "spurious_split": False,
            },
            {
                "iteration": 2,
                "regret": None,
                "full_best_gain": 0.0,
                "same_split": True,
                "spurious_split": False,
            }
        ],
    )

    summary = summarize_history(sketch, trees_built=2)

    assert summary["activation_iteration"] == 2
    assert summary["history_decision_rate"] == 0.5
    assert summary["mean_sampled_rows"] == 50
    assert summary["mean_sampled_outputs"] == 10
    assert summary["all_indices_unique"] is True
    assert summary["split_diagnostic_nodes"] == 2
    assert summary["split_risk_nodes"] == 1
    assert summary["split_regret_weighted_p95"] == 0.1
    assert summary["split_match_rate"] == 0.5
    assert summary["spurious_split_rate"] == 0.0


def test_baseline_ratios_are_added_to_every_record():
    records = [
        {
            "variant": "full",
            "accuracy": 0.8,
            "f1_weighted": 0.75,
            "train_seconds": 10.0,
            "inference_median_ms": 4.0,
        },
        {
            "variant": "hasboost",
            "accuracy": 0.81,
            "f1_weighted": 0.76,
            "train_seconds": 5.0,
            "inference_median_ms": 2.0,
        },
    ]

    summarized = add_baseline_ratios(records)

    assert summarized[1]["train_speedup_vs_full"] == 2.0
    assert summarized[1]["inference_speedup_vs_full"] == 2.0
    assert summarized[1]["accuracy_delta_vs_full"] == pytest.approx(0.01)


def _run(case="full", **changes):
    row = dict(
        dataset="helena", scenario="main", case_id=case, variant=case,
        dataset_fingerprint="data", sample_fingerprint="sample",
        train_indices_fingerprint="train", test_indices_fingerprint="test",
        source_fingerprint="source", environment_fingerprint="env",
        measurement_fingerprint="protocol", seed=1, model_seed=1,
        split_seed=2, repeat_id="first", accuracy=0.8, f1_weighted=0.7,
        train_seconds=10.0, inference_median_ms=4.0,
    )
    row.update(changes)
    return row


def test_grouped_ratios_use_unique_matching_control_in_every_order():
    variant = _run("hasboost", train_seconds=5, inference_median_ms=2, accuracy=0.85,
                   f1_weighted=0.68, sketch_outputs=5, row_subsample=0.5)
    foreign = _run(split_seed=3, train_seconds=20, inference_median_ms=7, accuracy=0.7,
                   f1_weighted=0.5)
    for records in permutations([_run(), variant, foreign]):
        rows = add_grouped_baseline_ratios(records)
        result = rows[records.index(variant)]
        assert result["train_speedup_vs_full"] == 2
        assert result["inference_speedup_vs_full"] == 2
        assert result["accuracy_delta_vs_full"] == pytest.approx(0.05)
        assert result["f1_weighted_delta_vs_full"] == pytest.approx(-0.02)
        assert rows == add_grouped_baseline_ratios(rows)
    assert "train_speedup_vs_full" not in variant


@pytest.mark.parametrize("change", [
    dict(dataset="other"), dict(scenario="other"), dict(dataset_fingerprint="other"),
    dict(sample_fingerprint="other"), dict(train_indices_fingerprint="other"),
    dict(test_indices_fingerprint="other"), dict(split_seed=3), dict(seed=2, model_seed=2),
    dict(repeat_id="second"), dict(source_fingerprint="other"),
    dict(environment_fingerprint="other"), dict(measurement_fingerprint="other"),
])
def test_foreign_control_cannot_supply_a_ratio(change):
    row = add_grouped_baseline_ratios([_run(**change), _run("case")])[1]
    assert "train_speedup_vs_full" not in row
    assert row["baseline_status"] == "missing_baseline"


@pytest.mark.parametrize("controls,status", [
    ([], "missing_baseline"), ([_run(), _run(train_seconds=20)], "ambiguous_baseline"),
    ([_run(), _run("case")], "ambiguous_case"),
    ([_run()], "incomplete_key"),
])
def test_unproven_pairs_clear_all_stale_values(controls, status):
    stale = dict(accuracy_delta_vs_full=1, f1_weighted_delta_vs_full=2,
                 train_speedup_vs_full=3, inference_speedup_vs_full=4)
    variant = _run("case", **stale)
    if status == "incomplete_key":
        del variant["repeat_id"]
    row = add_grouped_baseline_ratios([variant, *controls])[0]
    assert not stale.keys() & row.keys()
    assert row["baseline_status"] == status
    if status == "incomplete_key":
        assert "repeat_id" in row["baseline_missing_fields"]


def _report(path, record, **overrides):
    metadata = dict(gpu="A100", python="3.10", numpy="1", cupy="11", scikit_learn="1",
                    cuda_runtime=12000, cuda_driver=12000, scenario="main")
    params = dict(repeat_id="first", dataset_seed=42, test_size=0.2, ntrees=10,
                  learning_rate=0.05, max_depth=5, min_data_in_leaf=20, predict_repeats=5,
                  skip_warmup=False, verbose=10, trajectory="none", trajectory_window=0,
                  trajectory_every=1, trajectory_lambda=1, record_selection_indices=False,
                  split_diagnostics=False, disable_case_diagnostics=False,
                  split_top_k=5, split_output_attribution=False)
    for key, value in overrides.items():
        (metadata if key in metadata else params)[key] = value
    metadata["parameters"] = params
    row = dict(record)
    for key in ("environment_fingerprint", "measurement_fingerprint", "repeat_id"):
        del row[key]
    path.write_text(json.dumps(dict(metadata=metadata, results=[row])), encoding="utf-8")
    return path


def test_bundle_matches_separate_reports_and_isolates_incompatible_series(tmp_path):
    control = _report(tmp_path / "a.json", _run(), run_id="a", case_ids=["full"])
    case = _report(tmp_path / "b.json", _run("case", train_seconds=5), run_id="b",
                   case_ids=["case"], sketch_outputs=4)
    legacy = tmp_path / "old.json"
    legacy.write_text(json.dumps(dict(metadata={}, results=[
        dict(dataset="helena", scenario="main", case_id="case", variant="case",
             seed=None, train_speedup_vs_full=42)])), encoding="utf-8")
    foreign = _report(tmp_path / "c.json", _run("case"), gpu="other")
    records = load_records([foreign, case, control, legacy])
    paths = save_combined_bundle(records, tmp_path / "out")
    result = json.loads(paths["json"].read_text(encoding="utf-8"))
    rows = result["results"]
    assert rows[1]["train_speedup_vs_full"] == 2
    assert rows[1]["source_report"] == "b.json"
    assert rows[1]["repeat_id"] == "first"
    assert [row["baseline_status"] for row in rows] == [
        "matched", "matched", "missing_baseline", "incomplete_key"]
    assert len(result["summary"]) == 4
    with paths["runs_csv"].open(encoding="utf-8") as stream:
        assert [row["train_speedup_vs_full"] for row in csv.DictReader(stream)] == [
            "1.0", "2.0", "", ""]
    with paths["summary_csv"].open(encoding="utf-8") as stream:
        assert sorted(row["train_speedup_vs_full_mean"] for row in csv.DictReader(stream)) == [
            "", "", "1.0", "2.0"]


@pytest.mark.parametrize("change", [
    dict(gpu="T4"), dict(cupy="12"), dict(ntrees=50), dict(dataset_seed=51),
    dict(test_size=0.1), dict(skip_warmup=True), dict(predict_repeats=50),
    dict(repeat_id="second"), dict(max_depth=3), dict(learning_rate=0.1),
    dict(split_mode="feature_groups"), dict(cuda_driver=12010),
])
def test_different_report_metadata_cannot_supply_a_control(tmp_path, change):
    control = _report(tmp_path / "a.json", _run(), **change)
    case = _report(tmp_path / "b.json", _run("case"))
    rows = add_grouped_baseline_ratios(load_records([control, case]))
    assert "train_speedup_vs_full" not in rows[1]
    assert rows[1]["baseline_status"] == "missing_baseline"


def test_repeat_ids_pair_within_each_repeat_and_summarize_by_treatment():
    records = [_run(), _run("case", sketch_outputs=4, train_seconds=5),
               _run(repeat_id="second", train_seconds=30),
               _run("case", repeat_id="second", sketch_outputs=5, train_seconds=10)]
    rows = add_grouped_baseline_ratios(records)
    assert [row["train_speedup_vs_full"] for row in rows] == [1, 2, 1, 3]
    assert aggregate_records(rows) == aggregate_records(reversed(rows))
    summary = [row for row in aggregate_records(rows) if row["case_id"] == "case"]
    assert [(row["sketch_outputs"], row["train_speedup_vs_full_mean"]) for row in summary] == [
        (4, 2), (5, 3)]


def test_conflicting_or_invalid_identity_and_metrics_cannot_supply_a_control(tmp_path):
    control = _report(tmp_path / "a.json", _run(inference_repeats=3))
    records = [*load_records([control]), _run(seed=4), _run(variant="case"),
               _run("case", repeat_id=[]), _run(train_seconds=0), _run("case")]
    rows = add_grouped_baseline_ratios(records)
    assert [row["baseline_status"] for row in rows] == [
        "conflicting_metadata", "conflicting_metadata", "conflicting_metadata",
        "incomplete_key", "invalid_metrics", "invalid_metrics"]
    assert all("train_speedup_vs_full" not in row for row in rows)


def test_legacy_reports_with_unknown_series_and_mixed_seeds_stay_separate():
    rows = [dict(dataset="helena", case_id="case", seed=seed, source_report=report,
                 train_speedup_vs_full=42, accuracy=0.8)
            for report, seed in (("a", None), ("a", 3), ("b", "1"))]
    summary = aggregate_records(add_grouped_baseline_ratios(rows))
    assert [(row["source_report"], row["runs"]) for row in summary] == [("a", 2), ("b", 1)]
    assert all(row["train_speedup_vs_full_mean"] is None for row in summary)


@pytest.fixture
def benchmark_stub(monkeypatch):
    pytest.importorskip("cupy")
    from experiments import benchmark_helena as bench

    monkeypatch.setattr(bench, "_git_revision", lambda: "test")
    monkeypatch.setattr(bench, "_git_dirty", lambda: False)
    monkeypatch.setattr(bench, "_gpu_name", lambda: "device")
    monkeypatch.setattr(bench, "_cleanup_gpu", lambda: None)
    monkeypatch.setattr(bench, "_synchronize", lambda: None)
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=iter(range(100)).__next__))
    pool = SimpleNamespace(used_bytes=lambda: 0, total_bytes=lambda: 0, n_free_blocks=lambda: 0)
    runtime = SimpleNamespace(driverGetVersion=lambda: 12000, runtimeGetVersion=lambda: 12000)
    monkeypatch.setattr(bench, "cp", SimpleNamespace(
        get_default_memory_pool=lambda: pool, get_default_pinned_memory_pool=lambda: pool,
        cuda=SimpleNamespace(runtime=runtime), __version__="11",
    ))
    monkeypatch.setattr(bench, "_DeviceMemorySampler", lambda: SimpleNamespace(
        start=lambda: None, stop=lambda: None, peak_used_bytes=0, baseline_used_bytes=0,
    ))
    observed, predicted = [], []

    def observe(features, labels, eval_sets):
        observed.append((features[:, 0], eval_sets[0]["X"][:, 0]))

    def predict(x):
        predicted.append(x[:, 0])
        return bench.np.full((len(x), 2), 0.5)

    monkeypatch.setattr(bench, "build_model", lambda *a: SimpleNamespace(
        params={"subsample": 1.0}, models=[], fit=observe,
        predict=predict,
    ))
    return bench, observed, predicted


def test_grouped_split_keeps_test_out_of_warmup_and_validation(tmp_path, monkeypatch, benchmark_stub):
    import numpy as np
    bench, observed, predicted = benchmark_stub
    x = np.repeat(np.arange(50), 2)
    ids = np.arange(100) + 77
    dataset = bench.LoadedDataset(bench.DATASETS["rt_iot2022"], x[:, None], x % 2, sample_indices=ids)
    monkeypatch.setattr(bench, "load_benchmark_dataset", lambda *a, **k: dataset)
    monkeypatch.setattr(sys, "argv", [
        "benchmark_helena", "--seeds", "1", "--split-seeds", "8",
        "--datasets", "rt_iot2022", "--split-mode", "feature_groups",
        "--output-dir", str(tmp_path), "--sketch-outputs", "1", "--case-ids", "full",
    ])
    bench.main()
    report, = tmp_path.glob("*.json")
    row, = add_grouped_baseline_ratios(load_records([report]))
    assert row["baseline_status"] == "matched"
    assert row["split_mode"] == "feature_groups"
    assert row["outer_split"]["shared_groups"] == row["validation_split"]["shared_groups"] == 0
    assert len(observed) == 2 and predicted
    with np.load(Path(row["split_indices_path"])) as split:
        fit, val, test = split["fit_indices"], split["validation_indices"], split["test_indices"]
        np.testing.assert_array_equal(split["sample_indices"], ids)
        np.testing.assert_array_equal(np.sort(np.r_[fit, val]), np.sort(split["train_indices"]))
        np.testing.assert_array_equal(np.sort(np.r_[fit, val, test]), np.arange(len(x)))
        assert len(np.unique(split["group_ids"])) == 50
        assert not set(x[test]) & set(x[np.r_[fit, val]])
        assert not set(x[val]) & set(x[fit])
        for trained, monitored in observed:
            np.testing.assert_array_equal(trained, x[fit])
            np.testing.assert_array_equal(monitored, x[val])
        for values in predicted:
            np.testing.assert_array_equal(values, x[test])
        assert row["train_indices_fingerprint"] == bench.array_fingerprint(fit, val)


def test_benchmark_report_round_trip_without_training(tmp_path, monkeypatch, benchmark_stub):
    """The CLI must keep the actual ordered split even with NPZ tracing off."""
    import numpy as np
    bench, observed, _ = benchmark_stub
    indices = np.arange(20, 40)
    dataset = bench.LoadedDataset(bench.DATASETS["helena"], indices[:, None],
                                  np.arange(20) % 2, sample_indices=indices)
    monkeypatch.setattr(sys, "argv", [
        "benchmark_helena", "--seeds", "1", "--split-seeds", "8",
        "--skip-warmup", "--repeat-id", "trial", "--output-dir", str(tmp_path),
        "--sketch-outputs", "1", "--case-ids", "full", "sketchboost_topk",
    ])
    monkeypatch.setattr(bench, "load_benchmark_dataset", lambda *a, **k: dataset)
    bench.main()

    report, = tmp_path.glob("*.json")
    original = json.loads(report.read_text(encoding="utf-8"))["results"]
    reloaded = add_grouped_baseline_ratios(load_records([report]))
    assert len(reloaded) == len(observed) == 2
    for row, prior, (train, test) in zip(reloaded, original, observed):
        assert row["baseline_status"] == prior["baseline_status"] == "matched"
        assert row["repeat_id"] == "trial"
        assert row["model_seed"] == 1 and row["split_seed"] == 8
        assert row["sample_fingerprint"] == bench.array_fingerprint(indices)
        assert row["train_indices_fingerprint"] == bench.array_fingerprint(train - 20)
        assert row["test_indices_fingerprint"] == bench.array_fingerprint(test - 20)
        assert row["train_speedup_vs_full"] == prior["train_speedup_vs_full"]


def test_aggregation_is_order_invariant_and_reports_sample_standard_deviation():
    records = [
        {
            "dataset": "helena",
            "scenario": "main",
            "case_id": "full",
            "variant": "full",
            "seed": 2,
            "accuracy": 0.6,
        },
        {
            "dataset": "helena",
            "scenario": "main",
            "case_id": "full",
            "variant": "full",
            "seed": 1,
            "accuracy": 0.8,
        },
    ]

    forward = aggregate_records(records, metrics=("accuracy",))
    backward = aggregate_records(reversed(records), metrics=("accuracy",))

    assert forward == backward
    assert forward[0]["runs"] == 2
    assert forward[0]["seeds"] == "1,2"
    assert forward[0]["accuracy_mean"] == pytest.approx(0.7)
    assert forward[0]["accuracy_std"] == pytest.approx(2**0.5 / 10)


def test_empty_history_has_no_uniqueness_claim():
    summary = summarize_history(
        SimpleNamespace(scheduler_trace=[], decision_trace=[]),
        trees_built=0,
    )

    assert summary["all_indices_unique"] is None


@pytest.mark.parametrize("field, left, right", [
    ("scheduler_patience_off", 1, 7),
    ("scheduler_robust_k", 0.5, 1.5),
    ("scheduler_cooldown_rounds", 0, 3),
    ("adaptive_budgets", [1, 2, 4], [1, 3, 4]),
])
def test_summary_separates_treatments_with_reused_case_id(field, left, right):
    rows = [_run(), _run("history", train_seconds=5, **{field: left}),
            _run(repeat_id="second"),
            _run("history", repeat_id="second", train_seconds=2, **{field: right})]
    for order in permutations(rows):
        paired = add_grouped_baseline_ratios(order)
        summary = [r for r in aggregate_records(paired) if r["case_id"] == "history"]
        assert len(summary) == 2
        assert all(r["baseline_status"] == "matched" for r in summary)
        by_speedup = {r["train_speedup_vs_full_mean"]: r for r in summary}
        assert by_speedup[2.0][field] == left
        assert by_speedup[5.0][field] == right
        assert all(r["runs"] == 1 for r in summary)


def test_summary_groups_json_and_tuple_budgets_without_mutating_the_inputs():
    rows = [_run("history", adaptive_budgets=[1, 2, 4]),
            _run("history", adaptive_budgets=(1, 2, 4), model_seed=2)]
    row, = aggregate_records(rows)
    assert row["runs"] == 2
    assert row["adaptive_budgets"] == [1, 2, 4]
    assert rows[1]["adaptive_budgets"] == (1, 2, 4)
