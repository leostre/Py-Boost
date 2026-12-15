"""Pure result aggregation for HASBoost diagnostic experiments."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
from statistics import mean, stdev
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

def summarize_history(
    sketch: Any,
    trees_built: int,
    gain_risk_threshold: float = 0.05,
) -> Dict[str, Any]:
    """Convert callback traces into compact JSON-serializable diagnostics."""
    scheduler_trace = list(getattr(sketch, "scheduler_trace", ()))
    decision_trace = list(getattr(sketch, "decision_trace", ()))
    all_split_trace = list(getattr(sketch, "split_diagnostics_trace", ()))
    split_trace = [item for item in all_split_trace if item.get('diagnostic_kind', 'current') == 'current']
    volatilities = [
        float(item["volatility"])
        for item in scheduler_trace
        if item.get("volatility") is not None
    ]
    activation_iteration: Optional[int] = None
    if decision_trace:
        activation_iteration = int(decision_trace[0]["iteration"])
    risk_trace = [item for item in split_trace if item.get("regret") is not None]
    split_regrets = [float(item["regret"]) for item in risk_trace]
    split_weights = [max(0.0, float(item["full_best_gain"])) for item in risk_trace]
    weighted_p95 = _weighted_quantile(split_regrets, split_weights, 0.95)
    measured_iterations = sorted({int(item["iteration"]) for item in split_trace})
    tree_risks = {
        iteration: _weighted_quantile(
            [
                float(item["regret"])
                for item in risk_trace
                if int(item["iteration"]) == iteration
            ],
            [
                max(0.0, float(item["full_best_gain"]))
                for item in risk_trace
                if int(item["iteration"]) == iteration
            ],
            0.95,
        )
        for iteration in measured_iterations
    }
    valid_tree_risks = [risk for risk in tree_risks.values() if risk is not None]
    applied_iterations = {int(item["iteration"]) for item in decision_trace}
    if gain_risk_threshold < 0:
        raise ValueError("gain_risk_threshold must be non-negative")
    evaluated_activations = [
        risk
        for iteration, risk in tree_risks.items()
        if iteration in applied_iterations and risk is not None
    ]
    early_regrets = [
        float(item["regret"]) for item in risk_trace if int(item["iteration"]) <= 5
    ]
    late_regrets = [
        float(item["regret"]) for item in risk_trace if int(item["iteration"]) > 10
    ]
    output_budgets = [
        int(item["output_budget"])
        for item in scheduler_trace
        if item.get("output_budget") is not None
    ]
    budget_transitions = sum(
        left != right for left, right in zip(output_budgets, output_budgets[1:])
    )
    full_budget_flags = [
        bool(item["budget_is_full"])
        for item in scheduler_trace
        if item.get("budget_is_full") is not None
    ]

    return {
        "history_decisions": len(decision_trace),
        "history_decision_rate": (
            len(decision_trace) / trees_built if trees_built else 0.0
        ),
        "activation_iteration": activation_iteration,
        "mean_volatility": mean(volatilities) if volatilities else None,
        "last_volatility": volatilities[-1] if volatilities else None,
        "mean_sampled_rows": (
            mean(item["rows"] for item in decision_trace) if decision_trace else None
        ),
        "mean_sampled_outputs": (
            mean(item["outputs"] for item in decision_trace) if decision_trace else None
        ),
        "all_indices_unique": (
            all(
                item["rows"] == item["unique_rows"]
                and item["outputs"] == item["unique_outputs"]
                for item in decision_trace
            )
            if decision_trace
            else None
        ),
        "split_diagnostic_iterations": len(measured_iterations),
        "split_diagnostic_nodes": len(split_trace),
        "prospective_diagnostic_nodes": len(all_split_trace) - len(split_trace),
        "split_risk_nodes": len(risk_trace),
        "spurious_split_rate": (
            mean(float(item.get("spurious_split", False)) for item in split_trace)
            if split_trace
            else None
        ),
        "split_match_rate": (
            mean(float(item["same_split"]) for item in split_trace)
            if split_trace
            else None
        ),
        "split_regret_mean": mean(split_regrets) if split_regrets else None,
        "split_regret_max": max(split_regrets) if split_regrets else None,
        "split_regret_weighted_p95": weighted_p95,
        "tree_risk_mean": (
            mean(valid_tree_risks)
            if valid_tree_risks
            else None
        ),
        "false_activation_rate": (
            mean(float(risk > gain_risk_threshold) for risk in evaluated_activations)
            if evaluated_activations
            else None
        ),
        "early_split_regret_mean": mean(early_regrets) if early_regrets else None,
        "late_split_regret_mean": mean(late_regrets) if late_regrets else None,
        "gain_risk_threshold": gain_risk_threshold,
        "mean_output_budget": mean(output_budgets) if output_budgets else None,
        "min_output_budget": min(output_budgets) if output_budgets else None,
        "max_output_budget": max(output_budgets) if output_budgets else None,
        "budget_transitions": budget_transitions if output_budgets else None,
        "full_budget_rate": mean(full_budget_flags) if full_budget_flags else None,
    }


def _weighted_quantile(
    values: Sequence[float],
    weights: Sequence[float],
    quantile: float,
) -> Optional[float]:
    """Small local adapter that keeps experiment aggregation dependency-light."""

    if not values:
        return None
    ordered = sorted(zip(values, weights), key=lambda pair: pair[0])
    total = sum(weight for _, weight in ordered)
    if total <= 0:
        return float(ordered[min(len(ordered) - 1, int(quantile * len(ordered)))][0])
    target = quantile * total
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= target:
            return float(value)
    return float(ordered[-1][0])


def add_baseline_ratios(
    records: Iterable[Mapping[str, Any]],
    baseline_variant: str = "full",
) -> List[Dict[str, Any]]:
    """Add quality deltas and train/inference speedups relative to a baseline."""
    output = [dict(record) for record in records]
    baseline = next(
        (record for record in output if record.get("variant") == baseline_variant),
        None,
    )
    if baseline is None:
        return output

    for record in output:
        record["accuracy_delta_vs_full"] = (
            record["accuracy"] - baseline["accuracy"]
        )
        record["f1_weighted_delta_vs_full"] = (
            record["f1_weighted"] - baseline["f1_weighted"]
        )
        record["train_speedup_vs_full"] = (
            baseline["train_seconds"] / record["train_seconds"]
            if record["train_seconds"]
            else None
        )
        record["inference_speedup_vs_full"] = (
            baseline["inference_median_ms"] / record["inference_median_ms"]
            if record["inference_median_ms"]
            else None
        )
    return output


SERIES_FIELDS = (
    "dataset", "scenario", "dataset_fingerprint", "sample_fingerprint",
    "source_fingerprint", "environment_fingerprint", "measurement_fingerprint",
)
PAIR_FIELDS = SERIES_FIELDS + (
    "train_indices_fingerprint", "test_indices_fingerprint", "split_seed", "model_seed", "repeat_id",
)
_ENVIRONMENT = ("gpu", "python", "numpy", "cupy", "scikit_learn", "cuda_driver", "cuda_runtime")
# Only shared settings belong here. The case, sketch budget and scheduler are treatments.
_MEASUREMENT = (
    "dataset_seed", "test_size", "ntrees", "learning_rate", "max_depth", "min_data_in_leaf",
    "predict_repeats", "skip_warmup", "verbose", "record_selection_indices",
    "trajectory", "trajectory_window", "trajectory_every", "trajectory_lambda",
    "split_diagnostics", "disable_case_diagnostics", "split_top_k", "split_output_attribution",
)
_RATIOS = (
    "accuracy_delta_vs_full", "f1_weighted_delta_vs_full",
    "train_speedup_vs_full", "inference_speedup_vs_full",
)


def _known(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "unknown", "none", "null", "n/a", "nan")
    return isinstance(value, (int, float)) and isfinite(value)


def _fingerprint(fields: Mapping[str, Any]) -> str:
    return sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()


def attach_pairing_metadata(record: Mapping[str, Any], metadata: Mapping[str, Any]) -> Dict[str, Any]:
    """Use the same report identities for an in-memory run and a reloaded JSON row."""
    row = dict(record)
    params = metadata.get("parameters")
    params = params if isinstance(params, Mapping) else {}
    conflicts = []

    def attach(field, value):
        if field in row and row[field] != value:
            conflicts.append(field)
        else:
            row[field] = value

    for key in PAIR_FIELDS:
        if key in metadata:
            attach(key, metadata[key])
    if "repeat_id" in params:
        attach("repeat_id", params["repeat_id"])
    if any(key in metadata for key in _ENVIRONMENT):
        if all(_known(metadata.get(key)) for key in _ENVIRONMENT):
            attach("environment_fingerprint", _fingerprint({key: metadata[key] for key in _ENVIRONMENT}))
        else:
            row.pop("environment_fingerprint", None)

    if any(key in params for key in _MEASUREMENT):
        settings = {key: params.get(key) for key in _MEASUREMENT}
        for key in ("split_mode", "max_samples", "profile_methods", "trajectory_subset_rows"):
            if params.get(key) is not None:
                settings[key] = params[key]
        for key in ("deterministic_leaf_values", "deterministic_histogram",
                    "deterministic_histogram_layout"):
            if key in row:
                settings[key] = row[key]
        if all(_known(value) or (key == "trajectory" and value == "none")
               for key, value in settings.items()):
            attach("measurement_fingerprint", _fingerprint(settings))
            if row.get("inference_repeats", params["predict_repeats"]) != params["predict_repeats"]:
                conflicts.append("inference_repeats")
        else:
            row.pop("measurement_fingerprint", None)
    if conflicts:
        row["pairing_conflicts"] = sorted(set(conflicts))
    return row


def add_grouped_baseline_ratios(
    records: Iterable[Mapping[str, Any]],
    baseline_case: str = "full",
    group_keys: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Compare unique cases within a proven repeat. Extra keys can only narrow a match."""
    fields = tuple(dict.fromkeys((*PAIR_FIELDS, *group_keys)))
    output = [dict(record) for record in records]
    grouped = defaultdict(list)
    for row in output:
        for field in (*_RATIOS, "baseline_missing_fields"):
            row.pop(field, None)
        missing = [
            key for key in (*fields, "case_id")
            if not _known(row.get(key)) or isinstance(row[key], bool)
        ]
        if missing:
            row["baseline_status"] = "incomplete_key"
            row["baseline_missing_fields"] = missing
        elif (
            row.get("pairing_conflicts")
            or row.get("seed", row["model_seed"]) != row["model_seed"]
            or (baseline_case == row["case_id"] == "full" and row.get("variant", "full") != "full")
        ):
            row["baseline_status"] = "conflicting_metadata"
        else:
            grouped[tuple(row[key] for key in fields)].append(row)

    for rows in grouped.values():
        counts = Counter(row["case_id"] for row in rows)
        controls = [row for row in rows if row["case_id"] == baseline_case]
        for row in rows:
            if len(controls) != 1:
                row["baseline_status"] = "ambiguous_baseline" if controls else "missing_baseline"
                continue
            if counts[row["case_id"]] > 1:
                row["baseline_status"] = "ambiguous_case"
                continue
            baseline = controls[0]
            if not all(_valid_metrics(item) for item in (baseline, row)):
                row["baseline_status"] = "invalid_metrics"
                continue
            row["baseline_status"] = "matched"
            row["accuracy_delta_vs_full"] = row["accuracy"] - baseline["accuracy"]
            row["f1_weighted_delta_vs_full"] = row["f1_weighted"] - baseline["f1_weighted"]
            row["train_speedup_vs_full"] = baseline["train_seconds"] / row["train_seconds"]
            row["inference_speedup_vs_full"] = baseline["inference_median_ms"] / row["inference_median_ms"]
    return output


def _valid_metrics(row: Mapping[str, Any]) -> bool:
    metrics = ("accuracy", "f1_weighted", "train_seconds", "inference_median_ms")
    return (
        all(type(row.get(key)) in (int, float) and isfinite(row[key]) for key in metrics)
        and row["train_seconds"] > 0 and row["inference_median_ms"] > 0
    )


DEFAULT_AGGREGATE_METRICS: Tuple[str, ...] = (
    "accuracy",
    "f1_weighted",
    "f1_macro",
    "f1_micro",
    "log_loss",
    "train_seconds",
    "inference_median_ms",
    "history_decision_rate",
    "activation_iteration",
    "get_weights_total_ms",
    "get_indexers_total_ms",
    *_RATIOS,
    "split_match_rate",
    "split_regret_mean",
    "split_regret_max",
    "split_regret_weighted_p95",
    "early_split_regret_mean",
    "late_split_regret_mean",
    "tree_risk_mean",
    "false_activation_rate",
    "spurious_split_rate",
    "mean_output_budget",
    "min_output_budget",
    "max_output_budget",
    "budget_transitions",
    "full_budget_rate",
    "cupy_pool_growth_mib",
    "gpu_peak_fit_delta_mib",
)


# Keep distinct treatments apart in summaries, even if a case name is reused.
_CASE_FIELDS = (
    "case_id", "variant", "row_subsample", "sketch_outputs", "smoothing_alpha",
    "stabilization_threshold", "destabilization_threshold", "min_warmup_rounds",
    "scheduler_window", "scheduler_min_observations", "scheduler_patience_on",
    "scheduler_patience_off", "scheduler_robust_k", "scheduler_cooldown_rounds",
    "scheduler_control_interval", "adaptive_budgets", "adaptive_safe_threshold", "adaptive_unsafe_threshold",
    "adaptive_patience_down", "adaptive_min_dwell_rounds",
    "adaptive_cooldown_after_increase_rounds", "spectral_diversity_weight",
    "scheduler_mode", "full_leaf_values",
)


def _group_value(key: str, value: Any) -> Any:
    # JSON stores the ordered grid as a list, the in-memory case uses a tuple.
    if key == "adaptive_budgets" and isinstance(value, (tuple, list)):
        if not all(type(budget) is int and budget > 0 for budget in value):
            raise ValueError("Invalid adaptive budget grid")
        return tuple(value)
    return value if _known(value) else None


def aggregate_records(
    records: Iterable[Mapping[str, Any]],
    metrics: Sequence[str] = DEFAULT_AGGREGATE_METRICS,
    group_keys: Sequence[str] = SERIES_FIELDS + _CASE_FIELDS + ("baseline_status",),
) -> List[Dict[str, Any]]:
    """Aggregate repeated seeds into deterministic mean and sample-std rows."""
    grouped = defaultdict(list)
    for record in records:
        group = tuple(_group_value(key, record.get(key)) for key in group_keys)
        # Unknown series from different reports cannot support a pooled estimate.
        if record.get("baseline_status") in ("incomplete_key", "conflicting_metadata"):
            group += (str(record.get("source_report", "")),)
        grouped[group].append(record)

    summary = []
    for group in sorted(grouped, key=lambda values: tuple(str(value) for value in values)):
        items = grouped[group]
        row: Dict[str, Any] = dict(zip((*group_keys, "source_report"), group))
        if isinstance(row.get("adaptive_budgets"), tuple):
            row["adaptive_budgets"] = list(row["adaptive_budgets"])
        row["runs"] = len(items)
        seeds = [item.get("model_seed", item.get("seed")) for item in items]
        seeds.sort(key=lambda seed: (0, seed) if type(seed) is int else (1, str(seed)))
        row["seeds"] = ",".join(map(str, seeds))
        for metric in metrics:
            values = [
                float(item[metric])
                for item in items
                if item.get(metric) is not None
                and isinstance(item.get(metric), (int, float))
                and not isinstance(item.get(metric), bool)
                and isfinite(item[metric])
                and (metric not in _RATIOS or item.get("baseline_status") == "matched")
            ]
            row[f"{metric}_mean"] = mean(values) if values else None
            row[f"{metric}_std"] = (
                stdev(values) if len(values) > 1 else 0.0 if values else None
            )
        summary.append(row)
    return summary
