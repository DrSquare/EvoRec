"""Part 4, Section 6: the training objective and the serving schedule belong together.

    python examples/part4_cache_age.py               (about 4 minutes; three models are trained)
    python examples/part4_cache_age.py --worlds 3    (the published table)

A list is computed, cached, and shown some hours later. The next-title objective assumes that
nothing happens in between. Multi-token training spreads the target over later titles with a
weight that decays with a half-life.
"""

from __future__ import annotations

import argparse

import pandas as pd

from _common import (
    END_DAY,
    RESULTS,
    SMALL,
    TEST_DAY,
    epochs,
    heron,
    heron_split,
    interval,
    pool,
    save,
    section,
    table,
)
from evorec.benchmark import heron_eligibility
from evorec.cf import ContinueWatching, ItemKNN
from evorec.sequence import EventModel
from evorec.serving import cluster_mean_ci, decay_weight, evaluate_at_cache_age

AGES = (0, 6, 12, 24, 48)


def models(seed: int) -> dict:
    e = epochs(20)
    return {
        "item-to-item": ItemKNN(),
        "item-to-item + next episode (rule)": ContinueWatching(ItemKNN()),
        "next title only": EventModel(epochs=e, seed=seed),
        "half-life 12 h": EventModel(epochs=e, half_life=12.0, seed=seed),
        "half-life 48 h": EventModel(epochs=e, half_life=48.0, horizon=168.0, seed=seed),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worlds", type=int, default=1, help="number of simulated logs")
    worlds = p.parse_args().worlds

    section("1. Training weight of a title watched h hours after the list was computed")
    rows = [
        {"half-life": f"{h} h", **{f"{x} h later": float(decay_weight(x, h)) for x in (2, 10, 30)}}
        for h in (12, 2)
    ]
    print(table(rows, 2))

    # The oldest list must have been computed after training ended, and every cache age must be
    # scored on the same plays. So the test starts max(AGES) hours after the cutoff.
    cutoff = TEST_DAY * 24
    start = cutoff + max(AGES)
    runs: dict = {}
    for w in range(worlds):
        log = heron(w)
        data, split = heron_split(log)
        eligible = heron_eligibility(log, END_DAY * 24)
        for name, m in models(w).items():
            m.fit(split.train)
            for age in AGES:
                r = evaluate_at_cache_age(m, data, start, age, eligible, trained_until=cutoff)
                runs.setdefault((name, age), []).append(r)
            print(f"  world {w}: {name}", flush=True)
    names = list(models(0))
    pooled = {k: pool(v) for k, v in runs.items()}

    section(f"2. MRR of the next new title by cache age, {worlds} simulated log(s)")
    wide = [
        {
            "model": n,
            **{f"{a} h": interval(pooled[n, a]["mrr"], pooled[n, a]["user"]) for a in AGES},
        }
        for n in names
    ]
    text = table(wide)
    print(text)

    section("3. Multi-token minus next title only, on the same plays")
    diff = []
    for name in ("half-life 12 h", "half-life 48 h"):
        for age in AGES:
            a, b = pooled[name, age], pooled["next title only", age]
            per_world = [
                x["mrr"].mean() - y["mrr"].mean()
                for x, y in zip(runs[name, age], runs["next title only", age])
            ]
            diff.append(
                {
                    "objective": name,
                    "cache age": f"{age} h",
                    "difference in MRR": interval(a["mrr"] - b["mrr"], a["user"], 4, sign=True),
                    "each world": ", ".join(f"{x:+.4f}" for x in per_world),
                }
            )
    print(table(diff))
    save(
        "part4_cache_age.md",
        f"# Part 4: MRR of the next new title by cache age\n\nSimulated logs: {worlds}. Each one has"
        " its own members, titles, and model seed. Models are trained on days 0 to 34, and all ages are"
        f" scored on the same plays from day {start // 24} on. 95% intervals resample members.\n\n"
        + text
        + "\n\n## Multi-token minus next title only, paired by play\n\n"
        + table(diff),
    )
    if not SMALL:
        long = []
        for (name, age), r in pooled.items():
            mean, lo, hi = cluster_mean_ci(r["mrr"], r["user"])
            long.append(dict(model=name, cache_age=age, mrr=mean, lo=lo, hi=hi))
        pd.DataFrame(long).round(5).to_csv(RESULTS / "part4_cache_age.csv", index=False)


if __name__ == "__main__":
    main()
