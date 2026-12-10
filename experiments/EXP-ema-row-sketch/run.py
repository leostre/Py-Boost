"""Compare full and 50% history Top-K row search at each EMA boosting step.

The fixed experiment trains Helena and Otto for 1,000 trees each with seed 42
on the archived benchmark's development split. The two trees share the same
ensemble state, outputs, features and full-row leaf estimates. EMA chooses
which tree updates the ensemble. Each run saves its plan, per-step metrics,
summary and plots in its own artifact directory.

Run without arguments to inspect the two plans without loading data or CUDA.
Use --execute to train both datasets, or --execute --dataset helena for one.
"""

import argparse
from copy import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = HERE.parent / "BL-sketchboost-helena-otto" / "artifacts" / "archived"
DATA_DIR = ROOT / "sketchboost-paper" / "data" / "processed"
DATASETS = ("helena", "otto")


def make_plan(dataset, data_dir):
    baseline_dir = ARCHIVE / dataset
    baseline = json.loads((baseline_dir / "plan.json").read_text())
    settings = json.loads((baseline_dir / "summary.json").read_text())["selected_params"]
    info = baseline["data_info"]
    return {
        "dataset": dataset,
        "features": str(data_dir / info["data"]),
        "target": str(data_dir / info["target"]),
        "baseline_settings": str((baseline_dir / "summary.json").relative_to(ROOT)),
        "test_size_reserved": 0.2,
        "model": {
            "loss": "crossentropy",
            "lr": baseline["evaluation_schedule"]["lr"],
            "max_depth": settings["max_depth"],
            "lambda_l2": settings["lambda_l2"],
            "min_data_in_leaf": settings["min_data_in_leaf"],
            "max_bin": 256,
            "colsample": 1.0,
            "subsample": 1.0,
            "use_hess": True,
            "gd_steps": 1,
            "full_leaf_values": True,
            "ntrees": 1000,
            "es": 0,
            "seed": 42,
            "sketch_method": "topk",
            "weight_transform": "sigmoidal",
            "history_subsample": 0.5,
            "sketch_outputs": info["nout"],
            "scheduler_mode": "current",
            "stabilization_threshold": 1.0,
            "destabilization_threshold": 1.0,
            "smoothing_alpha": 0.9,
            "min_warmup_rounds": 2,
        },
    }


class RowProbe:
    """Supply one fixed sketch decision and collect its existing node diagnostics."""

    scheduler_mode = "current"
    split_diagnostics_top_k = 0
    split_output_attribution = False
    split_refinement_shadow = False

    def __init__(self):
        self.control_timings = {}
        self.records = []
        self.decision = None

    def make_decision(self, grad, hess):
        return self.decision

    def needs_split_diagnostics(self):
        return True

    def record_split_diagnostics(self, group, depth, records):
        self.records.extend(records)


class PairedTreeBuilder:
    """Wrap one training step while returning only the tree selected by EMA."""

    def __init__(self, builder, history, train, loss_at, summarize_risks, xp, record):
        self.full_builder = copy(builder)
        self.full_builder.multioutput_sketch = None
        self.sketch_builder = copy(builder)
        self.probe = RowProbe()
        self.sketch_builder.multioutput_sketch = self.probe
        self.history = history
        self.train = train
        self.loss_at = loss_at
        self.summarize_risks = summarize_risks
        self.xp = xp
        self.record = record

    def __call__(self, features, grad, hess, sample_weight=None, grad_fn=None, *validation):
        if sample_weight is not None:
            raise ValueError("This experiment expects unweighted benchmark rows")
        trace = self.history.scheduler_trace[-1]
        use_sketch = trace["stable_regime"]
        if use_sketch:
            self.probe.decision = self.history.make_decision(grad, hess)
        else:
            self.probe.decision = self.history.make_shadow_decision(grad, hess)
        if self.probe.decision.output_indices.size != grad.shape[1]:
            raise RuntimeError("The row sketch must retain every output")
        self.probe.records.clear()
        self.probe.control_timings.clear()
        args = (features, grad, hess, sample_weight, grad_fn)
        if use_sketch:
            sketch = self.sketch_builder.build_tree(*args, *validation)
            full = self.full_builder.build_tree(*args)
        else:
            full = self.full_builder.build_tree(*args, *validation)
            sketch = self.sketch_builder.build_tree(*args)

        before = self.train["ensemble"]
        loss_before = self.loss_at(before)
        gains = self.tree_gains(grad, hess, sketch[2], full[2])
        risks = self.summarize_risks(self.probe.records)
        risk = risks.weighted_quantile
        if risks.spurious_split_count:
            risk = max(1.0, risk)
        row = {
            "iteration": trace["iteration"],
            "volatility": trace["volatility"],
            "stabilization_threshold": self.history.stabilization_threshold,
            "scheduler_reason": trace["reason"],
            "sketch_allowed": use_sketch,
            "applied_tree": "sketch" if use_sketch else "full",
            "status": "measured",
            "sketch_rows": int(self.probe.decision.row_indices.size),
            "loss_decrease_sketch": loss_before - self.loss_at(before + sketch[2]),
            "loss_decrease_full": loss_before - self.loss_at(before + full[2]),
            "tree_gain_sketch": gains[0],
            "tree_gain_full": gains[1],
            "split_regret": risk,
            "split_regret_max": risks.maximum,
        }
        self.record(row)
        return sketch if use_sketch else full

    def tree_gains(self, grad, hess, *predictions):
        params = self.full_builder.params
        grad_sum = grad.sum(axis=0, dtype=self.xp.float64)
        hess_sum = hess.sum(axis=0, dtype=self.xp.float64)
        root_score = (grad_sum ** 2 / (hess_sum + params["lambda_l2"])).sum()
        # With one gradient step and full-row leaf fitting, each prediction is
        # -lr * G_leaf / (H_leaf + lambda). This recovers the sum of leaf scores.
        return [
            float((-(grad * pred).sum(dtype=self.xp.float64) / params["lr"] - root_score)
                  / grad.shape[0])
            for pred in predictions
        ]


def loss_gap(row):
    return row["loss_decrease_full"] - row["loss_decrease_sketch"]


def summarize_rows(rows):
    import numpy as np

    groups = {"sketch": [], "full": [], "warmup_or_missing": []}
    for row in rows:
        group = row["applied_tree"] if row["scheduler_reason"] == "threshold_evaluated" else "warmup_or_missing"
        groups[group].append(loss_gap(row))
    result = {}
    for name, gaps in groups.items():
        result[name] = {"count": len(gaps)}
        if gaps:
            quantiles = np.quantile(gaps, [0.05, 0.5, 0.95])
            result[name].update(zip(("p05", "median", "p95"), map(float, quantiles)))

    evaluated = len(groups["sketch"]) + len(groups["full"])
    stages = []
    for start in range(0, len(rows), 100):
        counts = {"sketch": 0, "full": 0}
        gaps = {"sketch": [], "full": []}
        for row in rows[start:start + 100]:
            if row["scheduler_reason"] == "threshold_evaluated":
                tree = row["applied_tree"]
                counts[tree] += 1
                gaps[tree].append(loss_gap(row))
        stages.append({
            "first_iteration": start + 1,
            "last_iteration": min(start + 100, len(rows)),
            "counts": counts,
            "median_loss_gap": {tree: float(np.median(values)) if values else None
                                for tree, values in gaps.items()},
        })
    return {
        "iterations": len(rows),
        "coverage": len(groups["sketch"]) / evaluated if evaluated else None,
        "states": result,
        "both_states_observed": bool(groups["sketch"] and groups["full"]),
        "stages": stages,
    }


def write_plots(rows, threshold, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots()
    for tree in ("sketch", "full"):
        observed = [
            row for row in rows
            if row["scheduler_reason"] == "threshold_evaluated" and row["applied_tree"] == tree
        ]
        if observed:
            axis.scatter([row["volatility"] for row in observed],
                         [loss_gap(row) for row in observed], s=10, label=tree)
    if axis.collections:
        axis.legend(title="Дерево в ансамбле")
    axis.axvline(threshold, color="grey", linestyle="--")
    axis.axhline(0, color="grey", linewidth=1)
    axis.set(xlabel="Волатильность EMA", ylabel="Разница в снижении loss (full − sketch)")
    fig.savefig(output / "volatility-vs-loss.png", bbox_inches="tight")
    plt.close(fig)

    fig, (upper, lower) = plt.subplots(2, 1, sharex=True)
    iterations = [row["iteration"] for row in rows]
    upper.plot(iterations, [row["volatility"] for row in rows])
    upper.axhline(threshold, color="grey", linestyle="--")
    upper.set_ylabel("Волатильность EMA")
    lower.plot(iterations, [loss_gap(row) for row in rows])
    lower.axhline(0, color="grey", linewidth=1)
    lower.set(xlabel="Итерация", ylabel="Разница в снижении loss")
    fig.savefig(output / "trajectory.png", bbox_inches="tight")
    plt.close(fig)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_development(plan):
    import joblib
    import numpy as np
    from sklearn.model_selection import train_test_split

    from experiments.reproducibility import array_fingerprint

    features = np.asarray(joblib.load(plan["features"]), dtype=np.float32)
    labels, target = np.unique(np.asarray(joblib.load(plan["target"])).reshape(-1), return_inverse=True)
    model_params = plan["model"]
    if features.ndim != 2 or len(features) != len(target) or len(labels) != model_params["sketch_outputs"]:
        raise ValueError("Dataset dimensions differ from the archived benchmark plan")
    train_idx, _ = train_test_split(np.arange(len(target)), test_size=plan["test_size_reserved"],
                                    random_state=model_params["seed"])
    if np.unique(target[train_idx]).size != len(labels):
        raise ValueError("The development split must contain every output class")
    return features[train_idx], target[train_idx], {
        "train_rows": len(train_idx),
        "source_fingerprint": array_fingerprint(features, target),
        "split_fingerprint": array_fingerprint(train_idx),
    }


def run_dataset(plan, output, cp, source):
    from py_boost.gpu.history_boosting import HistoryBasedBoostingModel
    from py_boost.multioutput.split_diagnostics import summarize_split_risks

    output.mkdir()
    save_json(output / "plan.json", {**plan, **source})
    rows = []
    try:
        features, target, data = load_development(plan)
        model_params = plan["model"]
        save_json(output / "plan.json", {**plan, **source, **data})

        with (output / "iterations.jsonl").open("x", encoding="utf-8") as log:
            def record(row):
                if not all(
                    val is None or not isinstance(val, float) or math.isfinite(val)
                    for val in row.values()
                ):
                    raise ValueError(f"Non-finite diagnostic metric at iteration {row['iteration']}")
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                rows.append(row)

            class DiagnosticModel(HistoryBasedBoostingModel):
                def _fit(self, builder, build_info):
                    train = build_info["data"]["train"]

                    def loss_at(logits):
                        probabilities = self.loss.postprocess_output(logits)
                        return float(self.metric(train["target"], probabilities))

                    builder.build_tree = PairedTreeBuilder(
                        builder, self.multioutput_sketch, train, loss_at, summarize_split_risks, cp, record
                    )
                    super()._fit(builder, build_info)

            DiagnosticModel(**model_params).fit(features, target)
        if len(rows) != model_params["ntrees"]:
            raise RuntimeError(f"Expected {model_params['ntrees']} measurements, got {len(rows)}")
        write_plots(rows, model_params["stabilization_threshold"], output)
    except (Exception, KeyboardInterrupt) as error:
        save_json(output / "summary.json", {"status": "failed", "error": str(error), **summarize_rows(rows)})
        raise
    save_json(output / "summary.json", {"status": "finished", **summarize_rows(rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Local trusted benchmark data")
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts")
    parser.add_argument("--execute", action="store_true", help="Run the GPU experiment")
    args = parser.parse_args()
    plans = [make_plan(dataset, args.data_dir.resolve()) for dataset in ([args.dataset] if args.dataset else DATASETS)]
    if not args.execute:
        print(json.dumps(plans, indent=2))
        return

    import cupy as cp
    try:
        available = cp.cuda.runtime.getDeviceCount() > 0
    except cp.cuda.runtime.CUDARuntimeError:
        available = False
    if not available:
        parser.exit(1, "CUDA device unavailable. Run --execute on a host with a working NVIDIA driver.\n")

    sys.path.insert(0, str(ROOT))
    from experiments.reproducibility import source_fingerprint

    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    source = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_fingerprint": source_fingerprint(ROOT),
        "python": sys.version.split()[0],
        "cupy": cp.__version__,
        "device": device["name"].decode() if isinstance(device["name"], bytes) else device["name"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    for plan in plans:
        output = args.output_dir / f"{run_id}-{plan['dataset']}"
        print(output, flush=True)
        run_dataset(plan, output, cp, source)


if __name__ == "__main__":
    main()
