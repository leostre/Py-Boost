"""Rebuild the comparison table and figures from complete plain/profiled fit pairs."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st
from zipfile import ZipFile, Path as ZipPath

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
methods = ["uniform"] + [
    f"topk_{m}_{s}"
    for m in ["product", "centered_product", "correlation"]
    for s in ["full", "on_selection"]
]
labels = [
    "Равномерный",
    "Произведение · все",
    "Произведение · ½",
    "Центрированное · все",
    "Центрированное · ½",
    "Корреляция · все",
    "Корреляция · ½",
]
datasets = ["helena", "otto"]
seeds = [42, 43, 44]


def measure(src):
    plan = json.loads((src / "plan.json").read_bytes())
    records = {}
    for planned in plan:
        dataset, method, seed, profiled = key = tuple(
            planned[field] for field in ("dataset", "case", "seed", "profiled")
        )
        mode = "profiled" if profiled else "plain"
        record = json.loads(
            (src / f"{dataset}-{seed}-{method}-{mode}.json").read_bytes()
        )
        if key in records or not all(
            record[field] == value for field, value in planned.items()
        ):
            raise ValueError(f"Duplicate or mismatched run: {key}")
        if record["status"] != "complete" or record["stop_reason"] not in (
            "round_limit",
            "early_stopping",
        ):
            raise ValueError(f"Incomplete run: {key}")
        records[key] = record
    if (
        len(records) != 84
        or len({record["source_fingerprint"] for record in records.values()}) != 1
    ):
        raise ValueError("Expected 84 complete runs from one source version")
    rows = []
    for dataset in datasets:
        for method in methods:
            for seed in seeds:
                plain = records[dataset, method, seed, False]
                profiled = records[dataset, method, seed, True]
                uniform = records[dataset, "uniform", seed, False]
                assert (
                    plain["split_fingerprint"]
                    == profiled["split_fingerprint"]
                    == uniform["split_fingerprint"]
                )
                profile = profiled["stage_profile"]
                stages = profile["stage_ms"]
                rounds = profiled["rounds_executed"]
                rank = stages.get("feature_ranking", 0)
                assert rounds == len(profile["rounds"]) and math.isclose(
                    sum(
                        stages[k]
                        for k in (
                            "gradient_histograms",
                            "count_histograms",
                            "split_scoring",
                        )
                    ),
                    profile["split_search_ms"],
                )
                row = dict(
                    dataset=dataset,
                    method=method,
                    seed=seed,
                    plain_fit_ms=1000 * plain["train_seconds"],
                    plain_rounds=plain["rounds_executed"],
                    best_round=plain["best_round"],
                    validation_loss=plain["best_validation_log_loss"],
                    test_loss=plain["test_log_loss"],
                    delta_loss=plain["test_log_loss"] - uniform["test_log_loss"],
                    retained_splits=sum(plain["splits_per_retained_tree"]),
                    profile_rounds=rounds,
                    profile_fit_ms=profile["fit_ms"],
                    split_ms=profile["split_search_ms"],
                    unattributed_ms=profile["unattributed_fit_ms"],
                    split_percent=100 * profile["split_search_ms"] / profile["fit_ms"],
                    rank_ms_per_tree=rank / rounds,
                    split_ms_per_tree=profile["split_search_ms"] / rounds,
                    rank_plus_split_per_tree=(rank + profile["split_search_ms"])
                    / rounds,
                )
                row.update({f"stage_{k}_ms": v for k, v in stages.items()})
                rows.append(row)
    return rows


def render(rows, out):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#c6cdd2",
            "axes.labelcolor": "#263842",
            "text.color": "#20313b",
            "savefig.facecolor": "white",
        }
    )
    colors = ["#117b83", "#d37426", "#576bc2"]
    markers = ["o", "s", "^"]

    def vals(d, m, key):
        return [r[key] for r in rows if r["dataset"] == d and r["method"] == m]

    def plot(name, title, subtitle, specs):
        fig, axes = plt.subplots(
            2,
            len(specs),
            figsize=(3.6 * len(specs) + 3.6, 7.6),
            sharey=True,
            squeeze=False,
        )
        fig.subplots_adjust(
            left=0.215, right=0.975, top=0.81, bottom=0.15, hspace=0.52, wspace=0.25
        )
        fig.text(0.028, 0.96, title, fontsize=19, weight="bold", va="top")
        fig.text(0.028, 0.90, subtitle, fontsize=10, color="#4c6069")
        for i, d in enumerate(datasets):
            for j, (key, label, mult) in enumerate(specs):
                ax = axes[i, j]
                ax.set_title(label, fontsize=11, loc="left", pad=10)
                if j == 0:
                    ax.text(
                        -0.01,
                        1.22,
                        d.title(),
                        transform=ax.transAxes,
                        weight="bold",
                        fontsize=14,
                    )
                ax.grid(axis="x", alpha=0.23)
                ax.set_axisbelow(True)
                ax.tick_params(axis="y", length=0, pad=8)
                ax.tick_params(axis="x", labelsize=9)
                ax.xaxis.set_major_locator(MaxNLocator(5))
                for k, m in enumerate(methods):
                    v = [x * mult for x in vals(d, m, key)]
                    ax.plot([min(v), max(v)], [k, k], color="#bbc5ca", zorder=1)
                    for idx, x in enumerate(v):
                        ax.scatter(
                            x,
                            k + (idx - 1) * 0.14,
                            s=24,
                            color=colors[idx],
                            marker=markers[idx],
                            alpha=0.85,
                            zorder=3,
                        )
                    ax.scatter(
                        st.mean(v),
                        k,
                        s=35,
                        marker="|",
                        color="black",
                        linewidth=2,
                        zorder=4,
                    )
                ax.axvline(
                    0
                    if key == "delta_loss"
                    else st.mean(vals(d, "uniform", key)) * mult,
                    color="#81949a",
                    linestyle="--",
                    linewidth=1,
                    zorder=0,
                )
                ax.set_yticks(range(7), labels)
                ax.set_ylim(6.6, -0.65)
        handles = [
            Line2D([], [], color=c, marker=mk, ls="", label=f"Сид {s}")
            for c, mk, s in zip(colors, markers, seeds)
        ] + [
            Line2D([], [], marker="|", ls="", color="black", label="Среднее"),
            Line2D([], [], ls="--", color="#81949a", label="Среднее uniform"),
        ]
        fig.legend(
            handles=handles,
            ncol=5,
            loc="lower center",
            bbox_to_anchor=(0.54, 0.045),
            frameon=False,
        )
        fig.savefig(out / name, dpi=165)
        plt.close(fig)

    plot(
        "training.png",
        "Время обучения и качество на тесте",
        "Все — рейтинг по всем строкам обучения; ½ — по строкам дерева. Меньшие значения лучше.",
        [
            ("plain_fit_ms", "Обычный fit, с", 0.001),
            ("delta_loss", "Разность test log loss с uniform", 1),
        ],
    )
    plot(
        "stages.png",
        "Сколько стоит отбор признаков",
        "Время в мс на выполненное дерево. Для uniform расходы на выборку входят в штатные стадии.",
        [
            ("rank_ms_per_tree", "Ранжирование", 1),
            ("split_ms_per_tree", "Поиск сплита", 1),
            ("rank_plus_split_per_tree", "Ранжирование + поиск", 1),
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        type=Path,
        default=HERE / "evidence/series-s_3eugu5.zip",
        help="Archive or a directory containing plan.json and per-fit JSON files.",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts/rebuilt")
    args = parser.parse_args()
    if args.series.is_dir():
        rows = measure(args.series)
    else:
        with ZipFile(args.series) as archive:
            rows = measure(ZipPath(archive))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "measurements.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    render(rows, args.output_dir)


if __name__ == "__main__":
    main()
