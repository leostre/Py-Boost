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
from omegaconf import DictConfig, OmegaConf

HERE = Path(__file__).resolve().parent


def canonical_arm(arm):
    # Read pre-rename schedules and fold records without rewriting their run IDs.
    return {"legacy_gate": "unsigned", "legacy_callback": "signed"}.get(arm, arm)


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

    import joblib
    import mlflow
    import numpy as np
    from sklearn.model_selection import KFold, train_test_split

    data = Path(cfg.data).resolve()
    output = Path(cfg.output)
    if not output.is_absolute():
        output = HERE / output
    info = joblib.load(data / "data_info.pkl")
    revision = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    if cfg.resume:
        saved_schedule = json.loads((output / "schedule.json").read_text())
        if [(ds, fold, canonical_arm(arm), t) for ds, fold, arm, t in saved_schedule] != schedule:
            raise ValueError("Saved run schedule differs from the requested Hydra configuration")
        config_path = output / "config.yaml"
        if config_path.exists():
            resolved = OmegaConf.load(config_path)

            def plain(value):
                return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value

            for key in ("seed", "test_fraction", "n_splits", "datasets", "model", "protocol"):
                if plain(resolved.get(key)) != plain(cfg.get(key)):
                    raise ValueError(f"Saved configuration differs at {key}")
        else:
            OmegaConf.save(cfg, config_path, resolve=True)
        completed = {
            (row["dataset"], row["fold"], canonical_arm(row["arm"]), row["threshold"])
            for line in (output / "folds.jsonl").read_text().splitlines()
            if (row := json.loads(line)).get("status") == "completed"
        }
    else:
        output.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(cfg, output / "config.yaml", resolve=True)
        (output / "schedule.json").write_text(json.dumps(schedule, indent=2))
        completed = set()
    mlflow.set_tracking_uri(f"sqlite:///{output / 'mlflow.db'}")
    mlflow.set_experiment("legacy_callback_ablation")
    with (output / "folds.jsonl").open("a" if cfg.resume else "x", buffering=1) as log:
        for ds, tree_params in cfg.datasets.items():
            X, y = (joblib.load(data / info[ds][k]) for k in ("data", "target"))
            development, test = train_test_split(np.arange(len(y)), test_size=cfg.test_fraction, random_state=cfg.seed)
            folds = list(KFold(cfg.n_splits, shuffle=True, random_state=cfg.seed).split(development))
            for dataset, fold, arm, threshold in schedule:
                if dataset != ds:
                    continue
                key = (dataset, fold, arm, threshold)
                if key in completed:
                    continue
                train, val = (development[idx] for idx in folds[fold])
                params = {**cfg.model, **tree_params, "stabilization_threshold": threshold}
                name = f"{ds}-fold-{fold}-{arm}-{threshold}"
                print(name, flush=True)
                with mlflow.start_run(run_name=name) as active:
                    record = dict(dataset=ds, fold=fold, arm=arm, threshold=threshold,
                                  mlflow_run_id=active.info.run_id)
                    try:
                        mlflow.set_tags({"mlflow.source.git.commit": revision, "metric_split": "test"})
                        mlflow.log_params(dict(**params, arm=arm, fold=fold, dataset=ds,
                                               smoke=cfg.protocol.name == "smoke", data=str(data)))
                        if arm != "current":
                            mlflow.log_param("scheduler_modes", arm)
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
