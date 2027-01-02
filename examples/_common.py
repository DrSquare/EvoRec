"""Shared helpers for the example scripts."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from evorec.data import (
    HeronConfig,
    HeronLog,
    Interactions,
    Split,
    from_heron,
    simulate,
    temporal_split,
)
from evorec.serving import cluster_mean_ci

warnings.filterwarnings("ignore", message=".*not writable.*")

# EVOREC_SMALL=1 runs every example on a tiny log. The numbers are then meaningless. It
# exists for the smoke tests and for reading along.
SMALL = bool(os.environ.get("EVOREC_SMALL"))
RESULTS = Path(__file__).resolve().parents[1] / "results"

VALID_DAY, TEST_DAY, END_DAY = 28, 35, 42


def epochs(n: int) -> int:
    return 1 if SMALL else n


def heron(world: int = 0, **overrides) -> HeronLog:
    """One simulated log. Each world has its own members, titles, and random draws.

    A result from one world can be an accident of that world. Conclusions in the README use three.
    """
    size = dict(n_users=250, n_items=300) if SMALL else {}
    return simulate(HeronConfig(seed=7 + world, **size, **overrides))


def heron_split(log: HeronLog, validation: bool = False) -> tuple[Interactions, Split]:
    """Train on days 0 to 34 and test on days 35 to 41, or one week earlier for validation."""
    data = from_heron(log, break_at=[VALID_DAY * 24, TEST_DAY * 24])
    if validation:
        data = data.subset(data.ts < TEST_DAY * 24)
        return data, temporal_split(data, VALID_DAY * 24)
    return data, temporal_split(data, TEST_DAY * 24)


def pool(results: list[dict]) -> dict[str, np.ndarray]:
    """Stack results of ``evaluate_at_cache_age`` from several worlds, with distinct member IDs."""
    out = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
    out["user"] = np.concatenate([r["user"] + w * 1_000_000 for w, r in enumerate(results)])
    return out


def interval(values: np.ndarray, member: np.ndarray, digits: int = 3, sign: bool = False) -> str:
    """Mean with a 95% interval that resamples members."""
    s = "+" if sign else ""
    mean, lo, hi = (f"{x:{s}.{digits}f}" for x in cluster_mean_ci(values, member))
    return f"{mean} ({lo} to {hi})"


def fresh_row(r: dict, base: dict | None = None) -> dict:
    """MRR on all plays, on next episodes, and on the rest, plus a paired difference to ``base``."""
    nxt = r["next_episode"]
    row = {
        "MRR, all plays": interval(r["mrr"], r["user"]),
        "next episodes": r["mrr"][nxt].mean() if nxt.any() else np.nan,
        "other plays": r["mrr"][~nxt].mean(),
    }
    if base is not None:
        row["difference to the rule"] = interval(r["mrr"] - base["mrr"], r["user"], sign=True)
    return row


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def table(rows, digits: int = 3) -> str:
    """Markdown table from a list of dicts or a DataFrame."""
    df = pd.DataFrame(rows)

    def cell(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else f"{x:,.{digits}f}"
        if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
            return f"{x:,}"
        return str(x)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def save(name: str, text: str) -> None:
    """Write a result file. Small runs never overwrite the published results."""
    if SMALL:
        return
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(text.rstrip() + "\n", encoding="utf-8", newline="\n")
    print(f"\nsaved results/{name}")
