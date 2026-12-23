"""Draw the two feature/split-selection workflows used in the literature review."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig = plt.figure(figsize=(11.9, 3.2), dpi=160)
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1904), ylim=(512, 0))
ax.axis("off")
rows = [
    (
        "Отбор признаков до поиска лучшего порога",
        [
            "Отобрать признаки\nИстория gain: CBFS, EMA-FS, CRAFT-GBM\nТекущие остатки: GT-GBM",
            "Найти лучший порог\nдля каждого кандидата",
            "Выбрать сплит",
        ],
        "#eff7f4",
        "#79a096",
    ),
    (
        "UnbiasedGBM (Zhang et al.)",
        [
            "Найти лучший порог\nдля каждого доступного признака",
            "Выбрать сплит\nна первой отложенной части",
            "Проверить сплит\nна второй отложенной части",
        ],
        "#eef4f9",
        "#82a2bd",
    ),
]
for index, (heading, steps, fill, border) in enumerate(rows):
    y = 94 + 248 * index
    ax.text(
        47, y - 38, heading, fontsize=11, weight="bold", va="center", color="#203549"
    )
    for (left, right), step in zip([(42, 693), (747, 1245), (1301, 1860)], steps):
        ax.add_patch(
            FancyBboxPatch(
                (left, y),
                right - left,
                124,
                boxstyle="round,pad=0,rounding_size=18",
                facecolor=fill,
                edgecolor=border,
                linewidth=1,
            )
        )
        ax.text(
            (left + right) / 2,
            y + 62,
            step,
            fontsize=10,
            ha="center",
            va="center",
            color="#203549",
        )
    for left, right in [(700, 742), (1252, 1296)]:
        ax.annotate(
            "",
            (right, y + 62),
            (left, y + 62),
            arrowprops={"arrowstyle": "-|>", "color": "#546d80"},
        )
fig.savefig(Path(__file__).with_name("split-search-stages.png"))
