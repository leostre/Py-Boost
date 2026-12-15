"""Only a complete, current pair can supply five-task results to R7."""
import json
from pathlib import Path
import sys

import pytest

import six_analysis
import six_r6t
from budget_quality_worker import digest, write
from tfm_serving_core import request_plan

TASKS = [f"case_{n}" for n in range(5)]


def payloads():
    quality = dict(f1_macro=0.5, f1_weighted=0.6, loss=1.5)
    metrics = [dict(batch=batch, traffic=traffic, p50_ms=1., p95_ms=1.)
               for batch in (1, 32) for traffic in ("uniform", "skew")]
    boost = dict(status="R6T_boost_complete", new_trees=0, rows=[
        dict(family=family, codec=codec, model_arrays=123, own_pool_peak=256,
             quality=[dict(case=t, quality=quality) for t in TASKS],
             metrics=[dict(m, request_ms=[1.] * 32, task_schedule=[TASKS[i] for i in request_plan(5, 32, m["traffic"])]) for m in metrics])
        for family in ("full", "small", "posthoc") for codec in ("fp32", "int8")])
    tabpfn = dict(status="complete", mode="fit_with_cache", family="tabpfn_auto",
                  tasks=TASKS, context_fit_calls=5, gpu_ownership_verified=True,
                  shared_weight_bytes=64, nn_weight_updates=0, new_boosting_trees=0,
                  fits=[dict(case_id=t, seconds=0.25) for t in TASKS],
                  quality=[dict(case_id=t, quality=quality) for t in TASKS],
                  metrics=[dict(m, request_samples_ms=[dict(task_index=i, elapsed_ms=1.)
                                               for i in request_plan(5, 32, m["traffic"])], cuda_peak_allocated_bytes=1,
                                cuda_peak_reserved_bytes=2, cuda_allocated_bytes=1) for m in metrics])
    return boost, tabpfn


def simulate(tmp_path, monkeypatch, change=""):
    cfg = dict(quality_cases=TASKS, environment_root=str(tmp_path))
    config = tmp_path / "cfg.json"
    write(config, cfg)
    out = tmp_path / "output"
    out.mkdir()
    monkeypatch.setattr(sys, "argv", ["six_r6t.py", str(config), str(out)])
    boost, tabpfn = payloads()
    if change == "missing_context_count":
        del tabpfn["context_fit_calls"]
    elif change == "wrong_task":
        boost["rows"][0]["quality"][0]["case"] = "alien"
    elif change == "duplicate_mode":
        boost["rows"][0] = boost["rows"][1]
    elif change == "bad_measurement":
        tabpfn["metrics"][0].pop("p95_ms")
    elif change == "bad_schedule":
        tabpfn["metrics"][0]["request_samples_ms"][0]["task_index"] = 9
    elif change == "stale":
        write(out / "tabpfn-cached-auto.json", tabpfn)
    elif change in ("prediction_contract_failed", "resource_infeasible"):
        tabpfn = dict(status=change, error="diagnosis")

    def child(cmd, **kwargs):
        config = json.loads(Path(cmd[2]).read_text())
        is_boost = "--boost" in cmd
        if not is_boost and change == "stale":
            return
        path = Path(cmd[3]) / "boost-report.json" if is_boost else Path(cmd[3])
        payload = boost if is_boost else tabpfn
        if "r6t_attempt_id" in config:
            payload["attempt_id"] = config["r6t_attempt_id"]
            payload["config_sha256"] = digest(cmd[2])
        if change == "wrong_attempt" and is_boost:
            payload["attempt_id"] = "previous"
        write(path, payload)

    monkeypatch.setattr(six_r6t.subprocess, "run", child)
    six_r6t.run(cfg, out)
    path = out / "report.json"
    return cfg, path, json.loads(path.read_text())


@pytest.mark.parametrize("reason", [
    "prediction_contract_failed", "resource_infeasible", "missing_context_count",
    "wrong_attempt", "wrong_task", "duplicate_mode", "bad_measurement", "bad_schedule", "stale",
])
def test_zero_exit_with_bad_child_cannot_complete_pair(tmp_path, monkeypatch, reason):
    cfg, path, report = simulate(tmp_path, monkeypatch, reason)
    assert report["status"] == "R6T_incomplete"
    assert report["expected_tasks"] == 5 and report["paired_tasks"] == 0
    assert report["reason"]
    if reason in ("prediction_contract_failed", "resource_infeasible"):
        assert reason in report["reason"]
    cfg["six"] = dict(analysis_sources={"R6T": dict(path=str(path), sha256=digest(path))})
    monkeypatch.setattr(six_analysis, "check_native_environment", lambda cfg: {})
    output = tmp_path / "r7"
    six_analysis.run(cfg, output)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "six_directions_incomplete"
    assert summary["r6t"]["paired_tasks"] == 0 and summary["r6t"]["expected_tasks"] == 5
    assert report["reason"] in summary["r6t"]["reason"]
    assert not (output / "data/five_task_quality.csv").exists()


def test_completed_pair_is_verified_again_before_rollup(tmp_path, monkeypatch):
    cfg, path, report = simulate(tmp_path, monkeypatch)
    assert report["status"] == "R6T_complete" and report["paired_tasks"] == 5
    boost, tfm = six_analysis.read_pair(report, TASKS)
    assert len(boost["rows"]) == 6 and tfm["context_fit_calls"] == 5
    with pytest.raises(ValueError, match="coverage"):
        six_analysis.read_pair(dict(report, paired_tasks=4), TASKS)
    child = Path(report["tabpfn"]["path"])
    write(child, dict(tfm, status="resource_infeasible"))
    with pytest.raises(ValueError, match="hash|digest"):
        six_analysis.read_pair(report, TASKS)
    report["tabpfn"]["sha256"] = digest(child)
    with pytest.raises(ValueError, match="resource_infeasible"):
        six_analysis.read_pair(report, TASKS)
