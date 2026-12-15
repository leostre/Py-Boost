"""Compare full and 50% history Top-K row search at each EMA boosting step.

The fixed experiment trains Helena and Otto for 1,000 trees with seed 42 in
each of the signed and unsigned history modes on the archived development split.
The two trees share the same ensemble state, outputs, features and full-row
leaf fitting. By default EMA decides which tree updates the ensemble. With
--trajectory full the full tree always updates it, while EMA still evaluates
and logs its decision. Each run saves its plan, per-step metrics, summary and
plots in its own artifact directory.

Run without arguments to inspect all four plans without loading data or CUDA.
Use --execute to train, with --dataset and --history-mode to select one run.
"""

import argparse
import hashlib
from copy import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.parent / "BL-sketchboost-helena-otto" / "artifacts" / "review"
DATA_DIR = ROOT / "sketchboost-paper" / "data" / "processed"
DATASETS = ("helena", "otto")
HISTORY_MODES = ("unsigned", "signed")
# Manifest from the reviewed Helena/Otto baseline in ddb27e5c.
BASELINE_SHA256 = "fb577956f7974129a325fd951a4736fc49104727b4ca814e5ae065c14a6d3eb9"


def _verified_bytes(path, expected):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def make_plan(dataset, history_mode, data_dir, trajectory="ema"):
    if dataset not in DATASETS or history_mode not in HISTORY_MODES:
        raise ValueError("Unsupported dataset or history mode")
    manifest = _verified_bytes(BASELINE / "SHA256SUMS", BASELINE_SHA256)
    hashes = {name: digest for digest, name in
              (line.split() for line in manifest.decode("utf-8").splitlines())}
    plan = BASELINE / dataset / "plan.json"
    summary = BASELINE / dataset / "summary.json"
    baseline = json.loads(_verified_bytes(plan, hashes[f"{dataset}/plan.json"]))
    settings = json.loads(_verified_bytes(summary, hashes[f"{dataset}/summary.json"]))["selected_params"]
    info = baseline["data_info"]
    return {
        "dataset": dataset,
        "trajectory": trajectory,
        "features": str(data_dir / info["data"]),
        "target": str(data_dir / info["target"]),
        "baseline_settings": str(summary.relative_to(ROOT)),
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
            "scheduler_modes": history_mode,
            "stabilization_threshold": 1.0,
            "smoothing_alpha": 0.9,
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
    """Measure both tree candidates and return the update for this trajectory."""

    def __init__(self, builder, history, train, loss_at, summarize_risks, xp, record, trajectory):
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
        self.trajectory = trajectory

    def __call__(self, features, grad, hess, sample_weight=None, grad_fn=None, *validation):
        if sample_weight is not None:
            raise ValueError("This experiment expects unweighted benchmark rows")
        trace = self.history.scheduler_trace[-1]
        volatility = trace["scheduler_signal"]
        sketch_allowed = trace["stable_regime"]
        apply_sketch = self.trajectory == "ema" and sketch_allowed
        if apply_sketch:
            self.probe.decision = self.history.make_decision(grad, hess)
        else:
            self.probe.decision = self.history.make_shadow_decision(grad, hess)
        if self.probe.decision.output_indices.size != grad.shape[1]:
            raise RuntimeError("The row sketch must retain every output")
        self.probe.records.clear()
        self.probe.control_timings.clear()
        args = (features, grad, hess, sample_weight, grad_fn)
        if apply_sketch:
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
            "volatility": volatility,
            "stabilization_threshold": self.history.stabilization_threshold,
            "scheduler_reason": (
                "warmup_or_missing_observation" if volatility is None else "threshold_evaluated"
            ),
            "sketch_allowed": sketch_allowed,
            "applied_tree": "sketch" if apply_sketch else "full",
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
        return sketch if apply_sketch else full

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
    applied_counts = {"sketch": 0, "full": 0}
    for row in rows:
        applied_counts[row["applied_tree"]] += 1
        group = "warmup_or_missing"
        if row["scheduler_reason"] == "threshold_evaluated":
            group = "sketch" if row["sketch_allowed"] else "full"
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
                tree = "sketch" if row["sketch_allowed"] else "full"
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
        "applied_tree_counts": applied_counts,
        "coverage": len(groups["sketch"]) / evaluated if evaluated else None,
        "states": result,
        "both_states_observed": bool(groups["sketch"] and groups["full"]),
        "stages": stages,
    }


def write_plots(rows, threshold, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter

    # The first EMA ratio divides by epsilon because the prior EMA is still zero.
    initial = next((row for row in rows if row["iteration"] == 2), None)
    plot_rows = [row for row in rows if row is not initial]
    initial_label = ""
    if initial is not None and initial["volatility"] is not None:
        initial_label = (f"Шаг 2 (вне шкалы) · волатильность {initial['volatility']:.3g}"
                         f" · Δloss {loss_gap(initial):+.3g}")
    volatility_ticks = [threshold * value for value in (0, 0.5, 0.75, 1, 2, 5, 10)]
    volatility_label = "Волатильность EMA (лог. шкала выше порога)"

    fig, axis = plt.subplots(figsize=(8, 4.7), layout="constrained")
    for allowed, label in ((True, "разрешён"), (False, "запрещён")):
        observed = [
            row for row in plot_rows
            if row["scheduler_reason"] == "threshold_evaluated" and row["sketch_allowed"] == allowed
        ]
        if observed:
            axis.scatter([row["volatility"] for row in observed],
                         [loss_gap(row) for row in observed], s=12, alpha=0.65, label=label)
    if axis.collections:
        axis.legend(title="Скетчинг по решению EMA")
    axis.axvline(threshold, color="grey", linestyle="--")
    axis.axhline(0, color="grey", linewidth=1)
    axis.set_xscale("symlog", linthresh=threshold)
    axis.xaxis.set_major_locator(FixedLocator(volatility_ticks))
    axis.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    axis.set(xlabel=volatility_label, ylabel="Разница в снижении loss (full − sketch)")
    axis.set_title(initial_label, loc="left", fontsize=10)
    fig.savefig(output / "volatility-vs-loss.png", dpi=140)
    plt.close(fig)

    fig, (upper, lower) = plt.subplots(2, 1, sharex=True, figsize=(8, 6), layout="constrained")
    iterations = [row["iteration"] for row in rows]
    upper.plot(iterations, [None if row is initial else row["volatility"] for row in rows])
    upper.axhline(threshold, color="grey", linestyle="--")
    upper.set_yscale("symlog", linthresh=threshold)
    upper.yaxis.set_major_locator(FixedLocator(volatility_ticks))
    upper.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    upper.set_ylabel("Волатильность EMA\n(лог. шкала выше порога)")
    upper.set_title(initial_label, loc="left", fontsize=10)
    lower.plot(iterations, [loss_gap(row) for row in rows])
    lower.axhline(0, color="grey", linewidth=1)
    lower.set(xlabel="Итерация", ylabel="Разница в снижении loss")
    fig.savefig(output / "trajectory.png", dpi=140)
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
                        builder, self.multioutput_sketch, train, loss_at, summarize_split_risks, cp, record,
                        trajectory=plan["trajectory"],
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
    parser.add_argument("--history-mode", choices=HISTORY_MODES)
    parser.add_argument("--trajectory", choices=("ema", "full"), default="ema",
                        help="Let EMA choose the ensemble update, or always use the full tree")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Local trusted benchmark data")
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts")
    parser.add_argument("--execute", action="store_true", help="Run the GPU experiment")
    args = parser.parse_args()
    datasets = (args.dataset,) if args.dataset else DATASETS
    modes = (args.history_mode,) if args.history_mode else HISTORY_MODES
    plans = [make_plan(dataset, mode, args.data_dir.resolve(), args.trajectory)
             for mode in modes for dataset in datasets]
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
    trajectory_suffix = "-full" if args.trajectory == "full" else ""
    for plan in plans:
        mode = plan["model"]["scheduler_modes"]
        output = args.output_dir / f"{run_id}-{mode}-{plan['dataset']}{trajectory_suffix}"
        print(output, flush=True)
        run_dataset(plan, output, cp, source)


if __name__ == "__main__":
    main()
