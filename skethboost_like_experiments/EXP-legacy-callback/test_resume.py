"""Resume the real local MLflow journal with a deterministic stand-in for GPU fitting."""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

import run


@pytest.fixture
def journal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow")
    previous = mlflow.get_tracking_uri()
    data = tmp_path / "input"
    data.mkdir()
    with initialize_config_dir(version_base="1.3", config_dir=str(run.HERE / "config")):
        cfg = compose(config_name="experiment", overrides=["protocol=smoke"])
    del cfg.datasets.otto
    cfg.data, cfg.output = str(data), str(tmp_path / "runs")
    joblib.dump({"helena": {"data": "x.pkl", "target": "y.pkl"}}, data / "data_info.pkl")
    joblib.dump(np.arange(60).reshape(20, 3), data / "x.pkl")
    joblib.dump(np.arange(20) % 2, data / "y.pkl")
    attempts = []

    def fake_fit(arm, params, X, y, train, val, test):
        assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
        attempts.append(arm)
        return (dict(f1=0.25, attempted_rounds=1, history_decisions_applied=0, activation_rate=0.0),
                [dict(iteration=1, ratio=None, enabled=False, applied=False)])

    monkeypatch.setattr(run, "fit", fake_fit)
    try:
        yield cfg, attempts, mlflow
    finally:
        mlflow.set_tracking_uri(previous)


def snapshot(output):
    return {f.name: f.read_bytes() for f in output.iterdir() if f.is_file()}


def test_resume_checks_all_inputs_before_writing(journal, monkeypatch):
    cfg, attempts, mlflow = journal
    output = Path(cfg.output)
    run.main.__wrapped__(cfg)
    assert len(attempts) == 3
    cfg.resume = True
    moved = output.parent / "moved"
    shutil.copytree(cfg.data, moved)
    cfg.data = str(moved)
    run.main.__wrapped__(cfg)
    assert len(attempts) == 3
    log = output / "folds.jsonl"
    row = json.loads(log.read_text().splitlines()[0])
    original = log.read_bytes()
    log.write_bytes(original.replace(b'"signed"', b'"legacy_callback"').replace(b'"unsigned"', b'"legacy_gate"'))
    run.main.__wrapped__(cfg)
    assert len(attempts) == 3
    log.write_bytes(original)
    x = moved / "x.pkl"
    saved = x.read_bytes()
    joblib.dump(np.arange(60).reshape(20, 3)[::-1], x)
    changed = x.read_bytes()
    x.write_bytes(saved)
    config = output / "config.yaml"
    trace = output / row["trace"]
    cases = [(x, changed), (config, None), (output / "manifest.json", None),
             (output / "schedule.json", b"[]"),
             (log, b""), (log, log.read_bytes() + log.read_bytes()),
             (trace, b"wrong trace"), (log, b"{truncated"),
             (log, log.read_bytes().replace(b'"f1": 0.25', b'"f1": 0.75'))]
    for path, replacement in cases:
        previous = path.read_bytes()
        if replacement is None:
            path.unlink()
        else:
            assert previous != replacement
            path.write_bytes(replacement)
        before = snapshot(output)
        with pytest.raises(ValueError):
            run.main.__wrapped__(cfg)
        assert before == snapshot(output)
        assert len(attempts) == 3
        path.write_bytes(previous)

    before = snapshot(output)
    with monkeypatch.context() as patch:
        patch.setattr(run.subprocess, "check_output", lambda *a, **k: "a" * 40)
        with pytest.raises(ValueError, match="revision"):
            run.main.__wrapped__(cfg)
    with monkeypatch.context() as patch:
        patch.setattr("run_state.source_digest", lambda: "different")
        with pytest.raises(ValueError, match="source"):
            run.main.__wrapped__(cfg)
    with monkeypatch.context() as patch:
        patch.setattr("run_state.environment", lambda: {"python": "different"})
        with pytest.raises(ValueError, match="environment"):
            run.main.__wrapped__(cfg)
    cfg.model.lr = 0.02
    with pytest.raises(ValueError, match="settings"):
        run.main.__wrapped__(cfg)
    assert before == snapshot(output)
    cfg.model.lr = 0.015
    mlflow.MlflowClient().log_metric(row["mlflow_run_id"], "f1_fold_0", 0.9, step=1)
    before = snapshot(output)
    with pytest.raises(ValueError, match="MLflow"):
        run.main.__wrapped__(cfg)
    assert before == snapshot(output)
    assert len(attempts) == 3


def test_failed_attempt_does_not_hide_unfinished_fit(journal, monkeypatch):
    cfg, attempts, mlflow = journal
    valid_fit = run.fit

    def interrupt(*args):
        if attempts:
            raise RuntimeError("interrupted")
        return valid_fit(*args)

    monkeypatch.setattr(run, "fit", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        run.main.__wrapped__(cfg)
    log = Path(cfg.output) / "folds.jsonl"
    initial = log.read_text().splitlines()
    assert [json.loads(line)["status"] for line in initial] == ["completed", "failed"]
    cfg.resume = True
    monkeypatch.setattr(run, "fit", valid_fit)
    run.main.__wrapped__(cfg)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(attempts) == len(set(attempts)) == 3
    assert len(rows) == len({row["mlflow_run_id"] for row in rows}) == 4
    assert log.read_text().splitlines()[:2] == initial
    mlflow.delete_run(rows[0]["mlflow_run_id"])
    with pytest.raises(ValueError):
        run.main.__wrapped__(cfg)
    assert len(attempts) == 3
