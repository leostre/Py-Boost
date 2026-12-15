"""Validate a sealed R6T pair before consuming any measurements."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from tfm_serving_core import request_plan


FAMILIES = {(family, codec) for family in ("full", "small", "posthoc") for codec in ("fp32", "int8")}
MODES = {(batch, traffic) for batch in (1, 32) for traffic in ("uniform", "skew")}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _records(data, field, keys, expected):
    rows = data.get(field)
    _require(isinstance(rows, list) and all(isinstance(r, dict) for r in rows), f"Invalid {field}")
    actual = [tuple(r.get(k) for k in keys) for r in rows]
    _require(Counter(actual) == Counter(expected), f"Missing, duplicate or unexpected {field} keys")
    return rows


def _numbers(row, *fields):
    for field in fields:
        value = row.get(field) if isinstance(row, dict) else None
        _require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"Invalid {field}")


def validate_measurements(boost, tfm, tasks):
    """Check completeness separately from attempt provenance, also for historical audits."""
    _require(isinstance(tasks, list) and len(tasks) == len(set(tasks)) == 5, "Expected five unique tasks")
    for child, status in ((boost, "R6T_boost_complete"), (tfm, "complete")):
        _require(isinstance(child, dict), "Missing child report")
        if child.get("status") != status:
            raise ValueError(f"Expected {status}, got {child.get('status')}: {child.get('error', '')}")
    _require(tfm.get("mode") == "fit_with_cache" and tfm.get("family") == "tabpfn_auto",
             "Incorrect TabPFN mode")
    _require(tfm.get("tasks") == tasks and tfm.get("context_fit_calls") == len(tasks),
             "Wrong tasks or context_fit_calls")
    _require(boost.get("new_trees") == tfm.get("nn_weight_updates") == tfm.get("new_boosting_trees") == 0,
             "Unexpected training counters")
    _require(isinstance(tfm.get("gpu_ownership_verified"), bool), "Missing GPU attribution")
    _numbers(tfm, "shared_weight_bytes")
    cases = [(t,) for t in tasks]
    for fit in _records(tfm, "fits", ("case_id",), cases):
        _numbers(fit, "seconds")
    rows = _records(boost, "rows", ("family", "codec"), FAMILIES)
    for row in [*rows, tfm]:
        tabpfn = row is tfm
        if not tabpfn:
            _numbers(row, "model_arrays", "own_pool_peak")
        for score in _records(row, "quality", ("case_id" if tabpfn else "case",), cases):
            _numbers(score.get("quality"), "f1_macro", "f1_weighted", "loss")
        for m in _records(row, "metrics", ("batch", "traffic"), MODES):
            _numbers(m, "p50_ms", "p95_ms")
            samples = m.get("request_samples_ms" if tabpfn else "request_ms")
            indices = list(request_plan(len(tasks), 32, m["traffic"]))
            if tabpfn:
                _require(isinstance(samples, list) and all(isinstance(s, dict) for s in samples)
                         and [s.get("task_index") for s in samples] == indices,
                         "Invalid TabPFN request schedule")
                samples = [s.get("elapsed_ms") for s in samples]
            _require(isinstance(samples, list) and len(samples) == 32
                     and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in samples),
                     "Expected 32 valid request times")
            if tabpfn:
                _numbers(m, "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes", "cuda_allocated_bytes")
            else:
                schedule = m.get("task_schedule")
                _require(schedule == [tasks[i] for i in indices], "Invalid request schedule")


def _load(ref):
    data = Path(ref["path"]).read_bytes()
    _require(hashlib.sha256(data).hexdigest() == ref["sha256"], "R6T report hash mismatch")
    return json.loads(data)


def read_pair(report, tasks):
    _require(isinstance(report, dict), "Invalid R6T report")
    if report.get("status") != "R6T_complete":
        raise ValueError(report.get("reason") or f"Invalid R6T status: {report.get('status')}")
    _require(report.get("expected_tasks") == report.get("paired_tasks") == len(tasks),
             "Inconsistent R6T coverage")
    attempt = report.get("attempt_id")
    _require(isinstance(attempt, str) and attempt, "Missing attempt ID")
    config = _load(report["config"])
    _require(isinstance(config, dict) and config.get("r6t_attempt_id") == attempt and config.get("quality_cases") == tasks,
             "Unexpected R6T configuration or attempt")
    boost, tfm = (_load(report[key]) for key in ("boost", "tabpfn"))
    for child in (boost, tfm):
        _require(isinstance(child, dict) and child.get("attempt_id") == attempt
                 and child.get("config_sha256") == report["config"]["sha256"],
                 "Stale R6T child or different configuration")
    validate_measurements(boost, tfm, tasks)
    return boost, tfm
