"""Full-training benchmark for the feature samplers on Helena and Otto.

Run via experiments.benchmark_helena --scenario sketchboost_feature_sampling.
The default series pairs ordinary and profiled fits on paper fold 0, with
validation early stopping and a separate test set. --dry-plan prints the
schedule. Each fit writes its configuration, stopping history, test score
and optional per-round CUDA profile to its own JSON file.
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
import tempfile
from time import perf_counter

import cupy as cp
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, train_test_split

from experiments.benchmark_datasets import _load_otto
from experiments.core.sketchboost_stage_profile import profile_sketchboost_stages
from experiments.reproducibility import array_fingerprint, source_fingerprint
from py_boost.gpu.sketch_boost import SketchBoost
from py_boost.sampling.bagging import BaseSampler
from py_boost.sampling.features import FEATURE_SCORES

SCENARIO = "sketchboost_feature_sampling"
ROOT = Path(__file__).resolve().parents[1]
PAPER_PARAMS = {
    "helena": dict(max_depth=6, min_data_in_leaf=2, lambda_l2=12.773936501814877),
    "otto": dict(max_depth=10, min_data_in_leaf=47, lambda_l2=3.8300337798107753),
}
CASES = {"uniform": ("uniform", "full")}
CASES.update({f"{mode}_{scope}": (mode, scope)
              for mode in FEATURE_SCORES for scope in ("full", "on_selection")})


@dataclass(frozen=True)
class Run:
    dataset: str
    seed: int
    case: str
    profiled: bool


def schedule():
    rng = np.random.default_rng(42)
    blocks = list(product(PAPER_PARAMS, (42, 43, 44)))
    rng.shuffle(blocks)
    runs = []
    for dataset, seed in blocks:
        for case in rng.permutation(list(CASES)).tolist():
            first_profiled = len(runs) % 4 == 2
            for profile in (first_profiled, not first_profiled):
                runs.append(Run(dataset, seed, case, profile))
    return runs


def settings(run):
    mode, scope = CASES[run.case]
    return dict(lr=0.015, ntrees=20_000, es=500, **PAPER_PARAMS[run.dataset], loss="crossentropy",
                metric="crossentropy", max_bin=256, use_hess=True, colsample=.5,
                subsample=.5, sketch_method=None, sketch_outputs={"helena": 100, "otto": 9}[run.dataset],
                feature_sampling=scope, feature_sampling_mode=mode, seed=run.seed)


def load_data(name):
    directory = ROOT / "sketchboost-paper" / "data"
    if name == "otto":
        return _load_otto(directory / "otto" / "train.csv")
    frame = pd.read_csv(directory / "helena.csv")
    y = frame.pop("class").to_numpy(dtype=np.int32)
    return frame.to_numpy(dtype=np.float32), y


def fold_zero(size):
    development, test = train_test_split(np.arange(size), test_size=.2, random_state=42)
    train, valid = next(KFold(5, shuffle=True, random_state=42).split(development))
    return development[train], development[valid], test


class StudyRows(BaseSampler):
    """Use a private row RNG and retain one device-side checksum per iteration."""

    def __init__(self, fraction, seed):
        super().__init__(fraction, axis=0)
        self.seed = seed

    def before_train(self, info):
        super().before_train(info)
        self.rng = cp.random.RandomState(self.seed)
        keys = np.random.default_rng(42).bit_generator.random_raw(self.length)
        self.keys = cp.asarray(keys)
        self.checksums = cp.empty(info["model"].ntrees, dtype=cp.uint64)

    def before_iteration(self, info):
        self.rng.shuffle(self.valid_sl)
        self.checksums[info["num_iter"]] = (self.keys * self.valid_sl).sum()

    def after_train(self, info):
        self.checksums = self.checksums[:info["num_iter"] + 1].get().tolist()
        self.keys = self.rng = self.valid_sl = self.indexer = None


def study_model(config):
    rows = StudyRows(config["subsample"], config["seed"])
    return SketchBoost(**{**config, "subsample": rows}, verbose=100)


def fit_and_measure(config, X, y, indices, profiled):
    train, valid, test = indices
    model = study_model(config)
    X_train, y_train = X[train], y[train]
    eval_sets = [{"X": X[valid], "y": y[valid]}]
    timing = profile_sketchboost_stages(model) if profiled else nullcontext()
    with timing as summarize:
        cp.cuda.get_current_stream().synchronize()
        started = perf_counter()
        model.fit(X_train, y_train, eval_sets=eval_sets)
        cp.cuda.get_current_stream().synchronize()
        elapsed = perf_counter() - started

    history = np.asarray(model.history)[:, 0]
    rounds = len(history)
    best = model.best_round
    if not np.isfinite(history).all() or best != history.argmin() + 1 or len(model.models) != best:
        raise ValueError("Validation history disagrees with the retained ensemble")
    stopped = rounds - best == config["es"]
    if not stopped and rounds != config["ntrees"]:
        raise ValueError("Fit ended before patience or the round limit")
    from experiments.benchmark_helena import _model_structure_fingerprint
    pred = model.predict(X[test])
    result = dict(train_seconds=elapsed, rounds_executed=rounds, best_round=int(best),
                  stop_reason="early_stopping" if stopped else "round_limit",
                  validation_log_loss=history.tolist(), best_validation_log_loss=float(history.min()),
                  test_log_loss=float(log_loss(y[test], pred, labels=np.arange(pred.shape[1]))),
                  row_checksums=model.params["subsample"].checksums,
                  splits_per_retained_tree=[int(t.feature_importance_split.sum()) for t in model.models],
                  model_structure_fingerprint=_model_structure_fingerprint(model),
                  prediction_fingerprint=array_fingerprint(pred))
    if summarize is not None:
        profile = summarize(elapsed)
        if [r["iteration"] for r in profile["rounds"]] != list(range(1, rounds + 1)):
            raise ValueError("Incomplete per-round CUDA profile")
        result["stage_profile"] = profile
    return result


def execute(run, directory):
    from experiments.benchmark_helena import _gpu_name, _git_revision
    config = settings(run)
    path = directory / f"{run.dataset}-{run.seed}-{run.case}-{'profiled' if run.profiled else 'plain'}.json"
    record = dict(**asdict(run), parameters=config, fold=0, split_seed=42, status="running")
    path.write_text(json.dumps(record))
    try:
        X, y = load_data(run.dataset)
        indices = fold_zero(len(X))
        train, valid, test = indices
        record.update(split_sizes=[len(i) for i in indices], split_fingerprint=array_fingerprint(*indices),
                      dataset_fingerprint=array_fingerprint(X, y), git_revision=_git_revision(),
                      source_fingerprint=source_fingerprint(ROOT), gpu=_gpu_name(), cupy=cp.__version__,
                      cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), cuda_driver=cp.cuda.runtime.driverGetVersion())
        warm = study_model({**config, "ntrees": 6})
        warm.fit(X[train], y[train], eval_sets=[{"X": X[valid], "y": y[valid]}])
        del warm
        record.update(fit_and_measure(config, X, y, indices, run.profiled), status="complete")
    except Exception as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.replace(path)
    print(path, flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=[SCENARIO], default=SCENARIO)
    parser.add_argument("--datasets", nargs="+", choices=PAPER_PARAMS, default=list(PAPER_PARAMS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44), default=[42, 43, 44])
    parser.add_argument("--case-ids", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--profile-sketchboost-stages", action="store_true", help="Run only the profiled half of each pair")
    parser.add_argument("--dry-plan", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/EXP-sketchboost-feature-sampling/artifacts/runs")
    args = parser.parse_args()
    runs = [r for r in schedule() if r.dataset in args.datasets and r.seed in args.seeds and
            r.case in args.case_ids and (not args.profile_sketchboost_stages or r.profiled)]
    plan = json.dumps([dict(**asdict(r), parameters=settings(r), fold=0, split_seed=42) for r in runs], indent=2)
    if args.dry_plan:
        print(plan)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="series-", dir=args.output_dir))
    (directory / "plan.json").write_text(plan)
    context = get_context("spawn")
    for run in runs:
        process = context.Process(target=execute, args=(run, directory))
        process.start()
        process.join()
        if process.exitcode != 0:
            raise SystemExit(f"Benchmark failed ({process.exitcode}): {run}, output: {directory}")
