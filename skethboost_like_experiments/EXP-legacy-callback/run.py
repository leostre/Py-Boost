"""Compare current, unsigned and signed histories on paired Helena and Otto folds.

Use the processed SketchBoost datasets. Keep the tree settings fixed and vary the
gate and weight histories. Write a seeded schedule, fold metrics in MLflow and
JSONL, and per-round gate scores and applied decisions. From the repository root
run PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py
data=/path/to/processed (one shell command). Add protocol=smoke for a short GPU check.
"""

import math
import gzip
import json
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import hydra
from omegaconf import DictConfig

from run_state import canonical_arm, completed_folds, digest, file_digest, initialize, prepare_inputs

HERE = Path(__file__).resolve().parent


def make_schedule(cfg):
    """Shuffle the complete arm × threshold factorial within each dataset/fold block."""
    modes = cfg.scheduler_modes
    modes = [modes] if isinstance(modes, str) else list(modes)
    if not modes or any(mode not in ("signed", "unsigned") for mode in modes):
        raise ValueError("scheduler_modes must select signed or unsigned")
    arms = ["current", *modes]
    thresholds = list(cfg.protocol.thresholds)
    folds = list(cfg.protocol.folds)
    for name, levels in (("arms", arms), ("thresholds", thresholds), ("folds", folds)):
        if not levels or len(levels) != len(set(levels)):
            raise ValueError(f"{name} must be nonempty and unique")
    if not cfg.datasets or cfg.n_splits < 2 or not 0 < cfg.test_fraction < 1:
        raise ValueError("Invalid dataset or split configuration")
    if any(type(f) is not int or not 0 <= f < cfg.n_splits for f in folds):
        raise ValueError("Fold indices must belong to the configured split")
    if any(not math.isfinite(t) or t <= 0 for t in thresholds):
        raise ValueError("Thresholds must be finite and positive")
    rng = random.Random(cfg.seed)
    schedule = []
    for ds in cfg.datasets:
        for fold in folds:
            block = [(ds, fold, arm, t) for t in thresholds for arm in arms]
            rng.shuffle(block)
            schedule.extend(block)
    return schedule


def fit(arm, params, X, y, train, val, test):
    import cupy as cp
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from experiments.core.metrics import METRICS
    from py_boost.gpu.history_boosting import HistoryBasedBoostingModel

    mode = None if arm == "current" else arm
    model = HistoryBasedBoostingModel(scheduler_modes=mode, **params)
    X_train, y_train, X_val, y_val, X_test = X[train], y[train], X[val], y[val], X[test]
    cp.cuda.Stream.null.synchronize()
    start = perf_counter()
    model.fit(X_train, y_train, eval_sets=[{"X": X_val, "y": y_val}])
    cp.cuda.Stream.null.synchronize()
    train_ms = 1000 * (perf_counter() - start)
    val_pred = model.predict(X_val)
    cp.cuda.Stream.null.synchronize()
    start = perf_counter()
    pred = model.predict(X_test)
    cp.cuda.Stream.null.synchronize()
    inference_ms = 1000 * (perf_counter() - start)
    target = y[test]
    labels = pred.argmax(axis=1)
    scores = {name: float(metric(target, labels)) for name, metric in METRICS.items()}
    indicator = target[:, None] == np.arange(pred.shape[1])
    eligible = indicator.any(axis=0) & ~indicator.all(axis=0)
    if eligible.any():
        scores["roc_auc"] = float(roc_auc_score(indicator[:, eligible], pred[:, eligible],
                                                average="weighted"))

    def logloss(truth, prob):
        matched = prob[np.arange(len(truth)), truth.astype(int)].astype(np.float64)
        return float(-np.log(np.clip(matched, 1e-7, 1 - 1e-7)).mean())

    sketch = model.multioutput_sketch
    applied = {item["iteration"] for item in sketch.decision_trace}
    trace = [{"iteration": r["iteration"], "ratio": r["scheduler_signal"],
              "enabled": r["stable_regime"], "applied": r["iteration"] in applied}
             for r in sketch.scheduler_trace]
    if (not trace or any(r["enabled"] != r["applied"] for r in trace)
            or len(applied) != sketch.decisions_applied):
        raise RuntimeError("The scheduled and applied sketch decisions disagree")
    leaves = float(np.mean([tree.max_leaves for tree in model.models]))
    test_loss = logloss(target, pred)
    scores.update(train_time=train_ms, inference_time=inference_ms,
                  ntrees=len(model.models), mean_leaves=leaves, mean_nodes=2 * leaves - 1,
                  val_score=logloss(y_val, val_pred), test_score=test_loss,
                  multiclass_logloss=test_loss, history_decisions_applied=len(applied),
                  attempted_rounds=len(trace), activation_rate=len(applied) / len(trace))
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError(f"Nonfinite metrics: {scores}")
    return scores, trace


@hydra.main(version_base="1.3", config_path="config", config_name="experiment")
def main(cfg: DictConfig):
    schedule = make_schedule(cfg)
    if cfg.plan_only:
        print(json.dumps(schedule, indent=2))
        return

    import mlflow

    data = Path(cfg.data).resolve()
    output = Path(cfg.output)
    if not output.is_absolute():
        output = HERE / output
    revision = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    inputs, fingerprints = prepare_inputs(cfg, data)
    identity = initialize(output, cfg, schedule, revision, fingerprints)
    database = (output / "mlflow.db").resolve()
    completed = set()
    if cfg.resume:
        readonly = f"sqlite:///{database.as_uri()}?mode=ro&uri=true"
        completed = completed_folds(output, schedule, identity, mlflow.MlflowClient(tracking_uri=readonly))
    if len(completed) == len(schedule):
        return
    mlflow.set_tracking_uri(f"sqlite:///{database}")
    mlflow.set_experiment("legacy_callback_ablation")
    with (output / "folds.jsonl").open("a", encoding="utf-8", buffering=1) as log:
        for dataset, fold, arm, threshold in schedule:
            if (dataset, fold, arm, threshold) in completed:
                continue
            X, y, test, folds = inputs[dataset]
            train, val = folds[fold]
            params = {**cfg.model, **cfg.datasets[dataset], "stabilization_threshold": threshold}
            name = f"{dataset}-fold-{fold}-{arm}-{threshold}"
            print(name, flush=True)
            with mlflow.start_run(run_name=name) as active:
                record = dict(dataset=dataset, fold=fold, arm=arm, threshold=threshold,
                              mlflow_run_id=active.info.run_id, manifest_sha256=identity)
                try:
                    mlflow.set_tags({"mlflow.source.git.commit": revision, "metric_split": "test"})
                    mlflow.log_params(dict(**params, arm=arm, fold=fold, dataset=dataset,
                                           smoke=cfg.protocol.name == "smoke", data=str(data)))
                    if arm != "current":
                        mlflow.log_param("scheduler_modes", arm)
                    scores, trace = fit(arm, params, X, y, train, val, test)
                    path = output / f"{name}-{active.info.run_id}.jsonl.gz"
                    with gzip.open(path, "xt", encoding="utf-8") as stream:
                        for item in trace:
                            stream.write(json.dumps(item, allow_nan=False) + "\n")
                    mlflow.log_artifact(str(path))
                    mlflow.log_metrics({f"{k}_fold_{fold}": v for k, v in scores.items()})
                    record.update(status="completed", trace=path.name, trace_sha256=file_digest(path), **scores)
                    mlflow.set_tag("fold_sha256", digest(record))
                except Exception as exc:
                    record.update(status="failed", error=str(exc))
                    log.write(json.dumps(record) + "\n")
                    raise
            # A row cannot represent a successful attempt before MLflow has closed it.
            log.write(json.dumps(record, allow_nan=False) + "\n")


if __name__ == "__main__":
    # An editable install may point at a different checkout than the one being hashed.
    sys.path.insert(0, str(HERE.parents[1]))
    # Preserve the original invocation while Hydra owns the effective settings.
    for flag, key in (("--data", "data"), ("--output", "output")):
        if flag in sys.argv:
            pos = sys.argv.index(flag)
            if pos + 1 >= len(sys.argv):
                raise SystemExit(f"{flag} needs a path")
            sys.argv[pos:pos + 2] = [f"{key}={sys.argv[pos + 1]}"]
    if "--smoke" in sys.argv:
        sys.argv[sys.argv.index("--smoke")] = "protocol=smoke"
    main()
