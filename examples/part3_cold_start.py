"""Part 3, Section 6: cold start is two problems.

python examples/part3_cold_start.py        (about 40 seconds)
"""

from __future__ import annotations

import numpy as np

from _common import END_DAY, SMALL, epochs, heron, heron_split, save, section, table
from evorec.benchmark import Popularity, cohort_table, evaluate, heron_eligibility
from evorec.cf import ItemKNN
from evorec.cold_start import PopularInContext, blended_lift, run_bandit
from evorec.metrics import rank_of
from evorec.serving import hide_unavailable, make_queries
from evorec.two_tower import TwoTowerRecommender


def main() -> None:
    log = heron()
    data, split = heron_split(log)
    eligible = heron_eligibility(log, END_DAY * 24)

    section("1. Four cells: new and existing members by new and existing titles")
    cells = []
    for name, model in (
        ("popularity", Popularity()),
        ("item-to-item", ItemKNN()),
        ("two-tower, hybrid", TwoTowerRecommender(epochs=epochs(3))),
    ):
        cells.append(cohort_table(evaluate(name, model.fit(split.train), split, eligible=eligible)))
    wide = {}
    for c in cells:
        for row in c.itertuples():
            key = f"{row.member} member, {row.title} title"
            wide.setdefault(key, {"cell": key, "targets": row.targets})[row.model] = row.recall
    text = table(wide.values())
    print("Recall@10 at the test cutoff:")
    print(text)

    section("2. A new member: popular overall, or popular on this device?")
    # First play of each member who has no history at the cutoff.
    cold = split.cold_users()
    first = [np.flatnonzero(split.test.user == u)[0] for u in np.flatnonzero(cold)
             if (split.test.user == u).any()]  # fmt: skip
    device, target = split.test.device[first], split.test.item[first]
    by_device = PopularInContext().fit(split.train).scores_for(device)
    overall = np.tile(Popularity().fit(split.train).count, (len(first), 1))
    q = make_queries(data, split.test.user[first], split.test.ts[first])
    for name, s in (("popular overall", overall), ("popular on this device", by_device)):
        rr = 1 / rank_of(hide_unavailable(s, q, eligible), target)
        print(f"{name:24s} MRR {rr.mean():.3f}   ({len(first)} new members, so read with care)")

    section("3. Exploration: one of five titles is new, and it is the best one")
    appeal = np.array([0.10, 0.08, 0.05, 0.05, 0.13])
    shows = np.array([1000, 1000, 1000, 1000, 0])
    plays = np.array([100, 80, 50, 50, 0])
    rows = []
    for policy in ("greedy", "epsilon", "thompson"):
        r = run_bandit(policy, appeal, plays, shows, 5000, 50 if SMALL else 1000)
        rows.append(
            {"policy": policy, "plays per 5,000 shows": r.plays, "regret": r.regret,
             "best title shown most": f"{r.found_best:.0%}"}
        )  # fmt: skip
    print(table(rows, 0))
    print("Greedy gives up on the new title after a few unlucky impressions and never returns.")

    section("4. Why the cold segment needs its own row in the report")
    lift = blended_lift([0.05, 0.95], [-0.10, 0.01])
    print(f"5% of requests 10% worse, 95% of requests 1% better: overall {lift:+.2%}")
    save(
        "part3_cold_start.md",
        "# Part 3: Recall@10 in four cohort cells\n\n"
        + text
        + "\n\n# Exploration\n\n"
        + table(rows, 0),
    )


if __name__ == "__main__":
    main()
