"""Rebuild the comparison tables and figures from the eight saved run logs."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, LogLocator
import numpy as np
from scipy.stats import spearmanr, t


HERE = Path(__file__).resolve().parent
SERIES = {"ema": "20261210T142426.885128Z", "full": "20261214T101731.475472Z"}
CASES = [(dataset, mode) for dataset in ("Helena", "Otto") for mode in ("unsigned", "signed")]
TRAJECTORY_COLORS = {"ema": "#ad5000", "full": "#186b88"}
DECISION_COLORS = {True: "#186b88", False: "#ad5000"}
MIN_TEST_STEPS = 5
ALPHA = 0.05


def load_run(dataset, mode, trajectory):
    suffix = "-full" if trajectory == "full" else ""
    folder = HERE.parent / f"{SERIES[trajectory]}-{mode}-{dataset.lower()}{suffix}"
    plan = json.loads((folder / "plan.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "iterations.jsonl").read_text().splitlines()]
    assert summary["status"] == "finished", folder
    assert [row["iteration"] for row in rows] == list(range(1, 1001)), folder
    assert plan.get("trajectory", "ema") == trajectory, folder
    assert plan["dataset"] == dataset.lower() and plan["model"]["scheduler_modes"] == mode, folder
    assert all(row["status"] == "measured" for row in rows), folder
    assert all(row["sketch_rows"] == plan["train_rows"] // 2 for row in rows), folder
    assert all(row["stabilization_threshold"] == plan["model"]["stabilization_threshold"]
               for row in rows), folder
    assert rows[0]["volatility"] is None and not rows[0]["sketch_allowed"], folder
    for row in rows[1:]:
        assert np.isfinite(row["volatility"]), (folder, row["iteration"])
        assert row["sketch_allowed"] == (row["volatility"] < row["stabilization_threshold"]), row
        assert row["scheduler_reason"] == "threshold_evaluated", row
    for row in rows:
        applied = "sketch" if trajectory == "ema" and row["sketch_allowed"] else "full"
        assert row["applied_tree"] == applied, row

    values = {key: np.array([row[key] for row in rows], dtype=float) for key in (
        "volatility", "loss_decrease_full", "loss_decrease_sketch", "tree_gain_full",
        "tree_gain_sketch", "split_regret", "split_regret_max",
    )}
    for key in ("loss_decrease_full", "loss_decrease_sketch", "tree_gain_full", "tree_gain_sketch"):
        assert np.isfinite(values[key]).all(), (folder, key)
    assert (values["loss_decrease_full"] > 0).all(), folder
    return {
        **values,
        "folder": folder.name,
        "plan": plan,
        "t": np.array([row["iteration"] for row in rows]),
        "allowed": np.array([row["sketch_allowed"] for row in rows]),
        "gap": values["loss_decrease_full"] - values["loss_decrease_sketch"],
        "gain_gap": values["tree_gain_full"] - values["tree_gain_sketch"],
    }


def summarize_groups(run):
    groups = {}
    for label, decision in (("allow", True), ("deny", False)):
        mask = (run["t"] >= 3) & (run["allowed"] == decision)
        gap = run["gap"][mask]
        relative = gap / run["loss_decrease_full"][mask]
        groups[label] = {
            "n": len(gap),
            "p05": float(np.quantile(gap, 0.05)),
            "median": float(np.median(gap)),
            "p95": float(np.quantile(gap, 0.95)),
            "max": float(gap.max()),
            "max_iteration": int(run["t"][mask][gap.argmax()]),
            "median_relative": float(np.median(relative)),
        }
    return groups


def summarize_episodes(run, first_measured):
    indices = np.flatnonzero(run["t"] >= first_measured)
    decisions = run["allowed"][indices]
    boundaries = np.flatnonzero(decisions[1:] != decisions[:-1]) + 1
    episodes = []
    for steps in np.split(indices, boundaries):
        gap = run["gap"][steps]
        episodes.append({
            "first_iteration": int(run["t"][steps[0]]),
            "last_iteration": int(run["t"][steps[-1]]),
            "n": len(steps),
            "allowed": bool(run["allowed"][steps[0]]),
            "mean_gap": float(np.mean(gap)),
            "median_gap": float(np.median(gap)),
        })
    return episodes


def summarize_episode_lengths(episodes):
    groups = {"all": episodes, "allow": [episode for episode in episodes if episode["allowed"]],
              "deny": [episode for episode in episodes if not episode["allowed"]]}
    return {name: {"n": len(group),
                   "mean_steps": sum(episode["n"] for episode in group) / len(group) if group else None}
            for name, group in groups.items()}


def location_test(previous_scores, current_scores, difference, lag):
    # This is the influence series for current location minus previous location.
    scores = np.concatenate((-(previous_scores - previous_scores.mean()) / len(previous_scores),
                             (current_scores - current_scores.mean()) / len(current_scores)))
    variance = float(scores @ scores)
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * float(scores[k:] @ scores[:-k])
    n = len(scores)
    if variance <= 0:
        return None
    error = np.sqrt(variance * n / (n - 2))
    interval = t.ppf(0.975, df=n - 2) * error
    return {"p": float(2 * t.sf(abs(difference) / error, df=n - 2)),
            "pointwise_ci95": [float(difference - interval), float(difference + interval)]}


def median_scores(values, median):
    scale = values.std(ddof=1)
    if scale == 0:
        return None
    bandwidth = scale * len(values) ** (-0.2)
    density = np.exp(-0.5 * ((values - median) / bandwidth) ** 2).mean() / (np.sqrt(2 * np.pi) * bandwidth)
    return 0.5 * np.sign(values - median) / density


def test_transitions(run, episodes):
    transition_tests = []
    for previous, current in zip(episodes, episodes[1:]):
        old, new = (run["gap"][e["first_iteration"] - 1:e["last_iteration"]] for e in (previous, current))
        mean_difference = current["mean_gap"] - previous["mean_gap"]
        median_difference = current["median_gap"] - previous["median_gap"]
        transition = {
            "iteration": current["first_iteration"],
            "n_previous": len(old), "n_current": len(new),
            "current_allowed": current["allowed"],
            "mean_difference": mean_difference, "median_difference": median_difference,
            "mean": None, "median": None,
        }
        if min(len(old), len(new)) >= MIN_TEST_STEPS:
            lag = int(4 * ((len(old) + len(new)) / 100) ** (2 / 9))
            transition["lag"] = lag
            old_median, new_median = (median_scores(x, e["median_gap"]) for x, e in ((old, previous), (new, current)))
            transition["mean"] = location_test(old, new, mean_difference, lag)
            if old_median is not None and new_median is not None:
                transition["median"] = location_test(old_median, new_median, median_difference, lag)
        transition_tests.append(transition)
    return transition_tests


def adjust_transition_tests(results):
    family = sorted((transition[key] for runs in results.values() for run in runs.values()
                     for transition in run["transition_tests"] for key in ("mean", "median")
                     if transition[key] is not None), key=lambda test: test["p"])
    adjusted = 0.0
    for remaining, test in zip(range(len(family), 0, -1), family):
        adjusted = max(adjusted, min(1.0, remaining * test["p"]))
        test["p_holm"] = adjusted
    return len(family)


def summarize_tests(transitions):
    summary = {}
    for key in ("mean", "median", "either"):
        selected = ("mean", "median") if key == "either" else (key,)
        tested = sum(any(row[test] is not None for test in selected) for row in transitions)
        directions = [{row[f"{test}_difference"] * (1 if row["current_allowed"] else -1) < 0
                       for test in selected if row[test] is not None and row[test]["p_holm"] < ALPHA}
                      for row in transitions]
        significant = sum(bool(direction) for direction in directions)
        summary[key] = {"tested": tested, "significant": significant,
                        "share_of_all": significant / len(transitions) if tested else None,
                        "lower_when_allowed": directions.count({True}),
                        "higher_when_allowed": directions.count({False}),
                        "mixed_directions": directions.count({True, False})}
    return summary


def diagnostics(run):
    output = {}
    mask = run["t"] >= 3
    for field in ("volatility", "gain_gap", "split_regret", "split_regret_max"):
        valid = mask & np.isfinite(run[field])
        output[field] = {"n": int(valid.sum()),
                         "rho": float(spearmanr(run[field][valid], run["gap"][valid]).statistic)}
    return output


def write_episode_figures(results):
    rows = [(f"{case} · {trajectory}", run) for case, runs in results.items() for trajectory, run in runs.items()]
    labels = [label for label, _ in rows]
    y = np.arange(len(rows))
    colors = {"allow": "#186b88", "deny": "#ad5000"}
    decisions = {"allow": "Разрешение", "deny": "Запрет"}

    fig, (counts, lengths) = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True, layout="constrained")
    switches = [run["switch_count"] for _, run in rows]
    bars = counts.barh(y, switches, height=0.56, color="#59748b")
    counts.bar_label(bars, padding=4)
    counts.set(title="Переключения EMA", xlabel="Число переключений", xlim=(0, 1.16 * max(switches)))
    for group, offset, marker, color, label in (
        ("all", 0, "D", "#293946", "Все отрезки"),
        ("allow", -0.19, "o", colors["allow"], decisions["allow"]),
        ("deny", 0.19, "s", colors["deny"], decisions["deny"]),
    ):
        lengths.scatter([run["episode_lengths"][group]["mean_steps"] for _, run in rows],
                        y + offset, marker=marker, color=color, label=label, zorder=3)
    lengths.set(title="Средняя длина отрезка", xlabel="Шагов на отрезок", xlim=(0, None))
    for axis in (counts, lengths):
        axis.set_yticks(y, labels=labels)
        axis.set_ylim(len(rows) - 0.5, -0.5)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dce4e8", linewidth=0.8)
        axis.spines[["right", "top"]].set_visible(False)
    handles, legend = lengths.get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(HERE / "episode-summary.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(12, 4.7), layout="constrained")
    for position, (_, run) in zip(y, rows):
        for key, allowed in (("allow", True), ("deny", False)):
            ranges = [(episode["first_iteration"] - 0.5, episode["n"])
                      for episode in run["episodes"] if episode["allowed"] is allowed]
            axis.broken_barh(ranges, (position - 0.30, 0.60), facecolors=colors[key])
    axis.set(title="Решения EMA по ходу обучения", xlabel="Итерация", xlim=(0, 1000.5),
             ylim=(len(rows) - 0.5, -0.5))
    axis.set_yticks(y, labels=labels)
    axis.spines[["right", "top"]].set_visible(False)
    fig.legend([Patch(facecolor=colors[key]) for key in decisions], list(decisions.values()),
               loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(HERE / "ema-decision-timeline.png", dpi=180)
    plt.close(fig)


def write_episode_progress(results):
    fig, axes = plt.subplots(len(results), 2, figsize=(11, 9.5), sharex=True,
                            sharey="col", layout="constrained")
    for (name, runs), (lengths, counts) in zip(results.items(), axes):
        for trajectory, run in runs.items():
            episodes = run["episodes"]
            ends = [episode["last_iteration"] for episode in episodes]
            starts = [episode["first_iteration"] for episode in episodes]
            mean_length = np.cumsum([episode["n"] for episode in episodes]) / np.arange(1, len(episodes) + 1)
            color = TRAJECTORY_COLORS[trajectory]
            lengths.step(ends, mean_length, where="post", color=color, label=trajectory)
            counts.step([*starts, ends[-1]], [*range(len(episodes)), run["switch_count"]],
                        where="post", color=color)
        lengths.set_ylabel(name, fontsize=9)
        for axis in (lengths, counts):
            axis.grid(color="#dce4e8", linewidth=0.8)
            axis.set_axisbelow(True)
            axis.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_yscale("log", base=2)
    axes[0, 0].yaxis.set_major_locator(LogLocator(base=2))
    axes[0, 0].yaxis.set_major_formatter(FormatStrFormatter("%g"))
    axes[0, 1].set_ylim(bottom=0)
    axes[0, 0].set_title("Средняя длина отрезка, шагов · лог. шкала")
    axes[0, 1].set_title("Сколько переключений произошло")
    axes[0, 0].set_xlim(0, 1000)
    for axis in axes[-1]:
        axis.set_xlabel("Итерация")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(HERE / "ema-episode-progress.png", dpi=160)
    plt.close(fig)


def write_transition_figures(results):
    fig, axes = plt.subplots(len(results), 2, figsize=(11, 9.5), sharex=True, sharey=True, layout="constrained")
    tests = {"mean": ("#006b6b", "o", "Среднее"), "median": ("#8b3c79", "D", "Медиана")}
    nonsignificant_color = "#596774"
    for (name, runs), row in zip(results.items(), axes):
        for (trajectory, run), axis in zip(runs.items(), row):
            episodes = run["episodes"]
            values = [1e4 * e["mean_gap"] for e in episodes]
            starts = [e["first_iteration"] for e in episodes]
            ends = [e["last_iteration"] for e in episodes]
            axis.hlines(values, np.array(starts) - 0.5, np.array(ends) + 0.5,
                        colors=[DECISION_COLORS[e["allowed"]] for e in episodes], linewidth=1.6)
            axis.vlines(np.array(starts[1:]) - 0.5, values[:-1], values[1:], color="#9ba5ab", linewidth=0.4)
            for y, (key, (color, marker, _)) in zip((0.94, 0.85), tests.items()):
                significant = [s["iteration"] for s in run["transition_tests"]
                               if s[key] is not None and s[key]["p_holm"] < ALPHA]
                nonsignificant = [s["iteration"] for s in run["transition_tests"]
                                  if s[key] is not None and s[key]["p_holm"] >= ALPHA]
                axis.scatter(nonsignificant, [y] * len(nonsignificant), transform=axis.get_xaxis_transform(),
                             facecolors="none", edgecolors=nonsignificant_color, marker=marker,
                             s=18, linewidths=0.9, zorder=3)
                axis.scatter(significant, [y] * len(significant), transform=axis.get_xaxis_transform(),
                             color=color, marker=marker, s=24, zorder=4)
            axis.axhline(0, color="#53606a", linestyle="--", linewidth=0.8)
            axis.set_title(f"{name} · {trajectory}", loc="left", fontsize=10)
            axis.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_xlim(0, 1000)
    axes[0, 0].set_yscale("symlog", linthresh=1)
    for axis in axes[-1]:
        axis.set_xlabel("Итерация")
    handles = [Line2D([], [], color=DECISION_COLORS[state], label=label)
               for state, label in ((True, "Разрешение"), (False, "Запрет"))]
    for color, marker, label in tests.values():
        handles.append(Line2D([], [], color=color, marker=marker, linestyle="None", label=f"{label} · значимо"))
        handles.append(Line2D([], [], color=nonsignificant_color, marker=marker, markerfacecolor="none",
                              linestyle="None", label=f"{label} · незначимо"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(f"Средняя потеря от скетча в каждом отрезке EMA\nТесты на отрезках от {MIN_TEST_STEPS} шагов")
    fig.supylabel("Средняя Δloss × 10⁴ · симметричная лог. шкала")
    fig.savefig(HERE / "ema-period-means.png", dpi=160)
    plt.close(fig)

    rows = [(f"{case} · {trajectory}", run) for case, runs in results.items() for trajectory, run in runs.items()]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True, layout="constrained")
    for axis, key, title in zip(axes, tests, ("Равенство средних", "Равенство медиан")):
        total = np.array([run["switch_count"] for _, run in rows])
        tested = np.array([run["transition_summary"][key]["tested"] for _, run in rows])
        significant = np.array([run["transition_summary"][key]["significant"] for _, run in rows])
        share_significant = 100 * significant / total
        axis.barh(y, share_significant, color="#186b88", height=0.55, label="Значимо")
        axis.barh(y, 100 * (tested - significant) / total, left=share_significant,
                  color="#d7dee4", height=0.55, label="Проверено, незначимо")
        for i, n, k in zip(y, tested, significant):
            label = f"значимых {k} · незначимых {n - k}" if n else "тест не применялся"
            axis.text(103, i, label, fontsize=8, va="center", color="#293946")
        axis.set(title=title, xlabel="Доля всех переходов, %", xlim=(0, 158), ylim=(len(rows) - 0.5, -0.5))
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.set_yticks(y, labels=[label for label, _ in rows])
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e4e9ec", linewidth=0.8)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.16), frameon=False, ncol=2)
    fig.suptitle(f"Минимум для теста — {MIN_TEST_STEPS} шагов с каждой стороны перехода")
    fig.savefig(HERE / "ema-transition-test-coverage.png", dpi=160)
    plt.close(fig)


def write_figures(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, layout="constrained")
    names = list(results)
    for trajectory, offset in (("ema", -0.13), ("full", 0.13)):
        color = TRAJECTORY_COLORS[trajectory]
        y = np.arange(len(names)) + offset
        values = [results[name][trajectory] for name in names]
        for axis, group in zip(axes, ("allow", "deny")):
            median = [1e4 * v["groups"][group]["median"] for v in values]
            p95 = [1e4 * v["groups"][group]["p95"] for v in values]
            axis.hlines(y, median, p95, color=color, linewidth=1.5)
            axis.scatter(median, y, color=color, label=trajectory, zorder=3)
            axis.scatter(p95, y, color=color, marker="|", s=70, zorder=3)
    axes[0].set_title("Разрешённые шаги")
    axes[1].set_title("Запрещённые шаги")
    fig.suptitle("Потеря от скетча · точка — медиана, засечка — p95")
    for axis in axes:
        axis.set_xlabel("Δloss × 10⁴")
        axis.axvline(0, color="#53606a", linestyle="--", linewidth=1)
        axis.set_yticks(range(len(names)), labels=names)
        axis.invert_yaxis()
        axis.grid(axis="x", color="#dce4e8", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["right", "top"]].set_visible(False)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2, frameon=False)
    fig.savefig(HERE / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    results = {}
    full_runs = {}
    for dataset, mode in CASES:
        runs = {trajectory: load_run(dataset, mode, trajectory) for trajectory in SERIES}
        full_runs[dataset, mode] = runs["full"]
        plans = [run["plan"] for run in runs.values()]
        for field in ("model", "train_rows", "split_fingerprint", "source_fingerprint", "commit", "device", "cupy"):
            assert plans[0][field] == plans[1][field], (dataset, mode, field)
        results[f"{dataset} {mode}"] = comparison = {}
        for trajectory, run in runs.items():
            episodes = summarize_episodes(run, first_measured=3)
            comparison[trajectory] = {
                "run_id": run["folder"], "plan": run["plan"],
                "step_2_volatility": float(run["volatility"][1]),
                "applied_sketch_count": int(run["allowed"].sum()) if trajectory == "ema" else 0,
                "groups": summarize_groups(run), "diagnostics": diagnostics(run),
                "episodes": episodes, "episode_lengths": summarize_episode_lengths(episodes),
                "switch_count": len(episodes) - 1,
                "transition_tests": test_transitions(run, episodes),
            }

    gate_comparison = {}
    for dataset in ("Helena", "Otto"):
        unsigned, signed = (full_runs[dataset, mode] for mode in ("unsigned", "signed"))
        gate_comparison[dataset] = {
            "different_decisions": int(np.count_nonzero(unsigned["allowed"] != signed["allowed"])),
            "max_volatility_difference_after_initialization": float(np.max(np.abs(
                unsigned["volatility"][2:] - signed["volatility"][2:]))),
        }
    hypothesis_count = adjust_transition_tests(results)
    for runs in results.values():
        for run in runs.values():
            run["transition_summary"] = summarize_tests(run["transition_tests"])
    report_data = {"cases": results, "full_gate_comparison": gate_comparison,
                   "transition_analysis": {"min_steps": MIN_TEST_STEPS, "alpha": ALPHA,
                                           "holm_hypotheses": hypothesis_count}}
    (HERE / "metrics.json").write_text(json.dumps(report_data, indent=2, allow_nan=False) + "\n")
    write_episode_figures(results)
    write_episode_progress(results)
    write_transition_figures(results)
    write_figures(results)


if __name__ == "__main__":
    main()
