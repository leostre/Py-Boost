"""Compare current and legacy HASBoost callbacks on paired Helena and Otto folds.

Use the processed SketchBoost datasets. Keep the tree settings fixed and vary the
gate and weight histories. Write a seeded schedule, fold metrics in MLflow and
JSONL, and per-round gate scores and applied decisions. From the repository root
run PYTHONPATH=. python skethboost_like_experiments/EXP-legacy-callback/run.py
--data /path/to/processed (one shell command). Add --smoke for a short GPU check.
"""

import argparse
import gzip
import json
import random
import subprocess
from pathlib import Path
from time import perf_counter

import cupy as cp
import joblib
import mlflow
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, train_test_split

from callbacks import LegacyCallback, LegacyGate
from py_boost.gpu.accumulation.history_callback import WeightedHistorySampling
from experiments.core.metrics import METRICS
from py_boost.gpu.history_boosting import HistoryBasedBoostingModel

HERE = Path(__file__).resolve().parent
SEED = 42
TREES = {"helena": (6, 10.0), "otto": (8, 1.0)}
ARMS = {"current": WeightedHistorySampling, "legacy_gate": LegacyGate,
        "legacy_callback": LegacyCallback}
THRESHOLDS = (0.75, 1.0, 1.2, 1.5, 2.0)


def fit(arm, params, X, y, train, val, test):
    model = HistoryBasedBoostingModel(multioutput_sketch=ARMS[arm], **params)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/full"),
                        help="Fresh directory, relative to this script or absolute")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = HERE / args.output
    info = joblib.load(args.data / "data_info.pkl")
    revision = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    rng = random.Random(SEED)
    schedule = []
    for ds in TREES:
        for fold in range(1 if args.smoke else 5):
            block = [(ds, fold, arm, t) for t in ((1.0,) if args.smoke else THRESHOLDS)
                     for arm in ARMS]
            rng.shuffle(block)
            schedule.extend(block)
    output.mkdir(parents=True, exist_ok=False)
    (output / "schedule.json").write_text(json.dumps(schedule, indent=2))
    mlflow.set_tracking_uri(f"sqlite:///{output / 'mlflow.db'}")
    mlflow.set_experiment("legacy_callback_ablation")
    with (output / "folds.jsonl").open("x", buffering=1) as log:
        for ds, (depth, l2) in TREES.items():
            X, y = (joblib.load(args.data / info[ds][k]) for k in ("data", "target"))
            development, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED)
            folds = list(KFold(5, shuffle=True, random_state=SEED).split(development))
            for dataset, fold, arm, threshold in schedule:
                if dataset != ds:
                    continue
                train, val = (development[idx] for idx in folds[fold])
                params = dict(loss="crossentropy", metric="crossentropy", max_depth=depth,
                              lambda_l2=l2, min_data_in_leaf=1, lr=0.015,
                              ntrees=25 if args.smoke else 20000, es=500, seed=SEED,
                              history_subsample=0.2, subsample=1.0, sketch_outputs=5,
                              sketch_method="topk", weight_transform="sigmoidal",
                              smoothing_alpha=0.9, eps=1e-6, stabilization_threshold=threshold,
                              use_hess=True, full_leaf_values=True, deterministic_leaf_values=True,
                              deterministic_histogram=True, verbose=100)
                name = f"{ds}-fold-{fold}-{arm}-{threshold}"
                print(name, flush=True)
                with mlflow.start_run(run_name=name) as active:
                    record = dict(dataset=ds, fold=fold, arm=arm, threshold=threshold,
                                  mlflow_run_id=active.info.run_id)
                    try:
                        mlflow.set_tags({"mlflow.source.git.commit": revision, "metric_split": "test"})
                        mlflow.log_params(dict(**params, arm=arm, fold=fold, dataset=ds,
                                               smoke=args.smoke, data=str(args.data.resolve())))
                        scores, trace = fit(arm, params, X, y, train, val, test)
                        path = output / f"{name}.jsonl.gz"
                        with gzip.open(path, "wt") as stream:
                            for row in trace:
                                stream.write(json.dumps(row, allow_nan=False) + "\n")
                        mlflow.log_artifact(str(path))
                        mlflow.log_metrics({f"{k}_fold_{fold}": v for k, v in scores.items()})
                        record.update(status="completed", trace=path.name, **scores)
                    except Exception as exc:
                        record.update(status="failed", error=str(exc))
                        raise
                    finally:
                        log.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
