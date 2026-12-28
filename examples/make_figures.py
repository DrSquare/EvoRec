"""Draw the three result figures from the CSV files in results/. Needs matplotlib."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from _common import RESULTS

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
plt.rcParams.update(
    {"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
     "axes.edgecolor": GRID, "font.family": "DejaVu Sans"}
)  # fmt: skip


def _axis(ax, title: str, label: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(label)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)


def _dots(ax, d: pd.DataFrame, y: dict, right: float) -> None:
    pos = d["model"].map(y)
    ax.set_xlim(0, right)
    ax.hlines(pos, d["lo"], d["hi"], color=BLUE, lw=2)
    ax.plot(d["value"], pos, "o", color=BLUE, ms=8)
    for p, hi, v in zip(pos, d["hi"], d["value"]):
        ax.text(hi + 0.025 * right, p, f"{v:.3f}", va="center", fontsize=10, color=INK)


def benchmark() -> None:
    """Batch lists on both datasets. One dot and one interval per model."""
    d = {k: pd.read_csv(RESULTS / f"benchmark_{k}.csv") for k in ("ml-100k", "heron")}
    order = d["heron"][["model", "part"]]
    y = {m: len(order) - 1 - i for i, m in enumerate(order["model"])}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, k, title in zip(
        axes, d, ("MovieLens-100K, real ratings", "Heron, three simulated logs")
    ):
        _dots(ax, d[k], y, 0.28)
        for m in set(y) - set(d[k]["model"]):
            ax.text(0.006, y[m], "no series in this data", va="center", fontsize=10, color=MUTED)
        ax.set_yticks([y[m] for m in order["model"]])
        ax.set_yticklabels([f"{m}  (Part {p})" for m, p in zip(order["model"], order["part"])])
        ax.set_xticks([0, 0.1, 0.2])
        _axis(ax, title, "NDCG@10 on the full catalog, 95% interval")
    fig.tight_layout(w_pad=3)
    fig.savefig(RESULTS / "figures" / "benchmark.png", dpi=170)


def fresh_lists() -> None:
    """The same models with fresh lists, split into next episodes and all other plays."""
    d = pd.read_csv(RESULTS / "benchmark_heron_fresh.csv")
    order = d["model"].drop_duplicates().tolist()
    y = {m: len(order) - 1 - i for i, m in enumerate(order)}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True)
    for ax, part, title, right in zip(
        axes,
        ("all", "next episode", "other"),
        ("All plays", "Next episode of the last title", "All other plays"),
        (0.30, 1.25, 0.30),
    ):
        _dots(ax, d[d["plays"] == part], y, right)
        ax.set_yticks([y[m] for m in order], order)
        ax.set_xticks([0, 0.5, 1.0] if right > 1 else [0, 0.1, 0.2])
        _axis(ax, title, "MRR, 95% interval")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(RESULTS / "figures" / "fresh_lists.png", dpi=170)


def cache_age() -> None:
    d = pd.read_csv(RESULTS / "part4_cache_age.csv")
    color = {
        "item-to-item + next episode (rule)": GRAY,
        "next title only": BLUE,
        "half-life 12 h": ORANGE,
        "half-life 48 h": AQUA,
    }
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, c in color.items():
        g = d[d["model"] == name].sort_values("cache_age")
        ax.fill_between(g["cache_age"], g["lo"], g["hi"], color=c, alpha=0.10, lw=0)
        ax.plot(g["cache_age"], g["mrr"], "o-", color=c, lw=2, ms=6, label=name)
    ax.set_xticks([0, 6, 12, 24, 48])
    ax.set_ylim(0, None)
    ax.set_xlabel("Hours between computing the list and showing it")
    ax.set_ylabel("MRR of the next new title")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "cache_age.png", dpi=170)


if __name__ == "__main__":
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    benchmark()
    fresh_lists()
    cache_age()
