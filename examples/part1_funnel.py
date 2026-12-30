"""Part 1: the funnel, and where good titles are lost.

    python examples/part1_funnel.py        (about 20 seconds)

(1) Why a funnel exists: the latency arithmetic of Section 4.
(2) A four-stage funnel on the simulated Heron log.
(3) The exercise that closes Part 5: take recent sessions and find the stage where the title
    that the member ended up choosing was lost.
"""

from __future__ import annotations

import numpy as np

from _common import TEST_DAY, epochs, heron, heron_split, save, section, table
from evorec import toy
from evorec.benchmark import Popularity
from evorec.cf import ItemKNN
from evorec.funnel import STAGES, Funnel, loss_report, scoring_seconds
from evorec.serving import make_queries
from evorec.two_tower import TwoTowerRecommender


def main() -> None:
    section("1. Why 1,000,000 titles need stages")
    print(f"Accurate model on 1,000,000 titles: {scoring_seconds(1_000_000, 0.1):6.0f} s")
    print(f"Accurate model on       500 titles: {scoring_seconds(500, 0.1) * 1000:6.0f} ms")
    print("Illustrative volumes of Figure 3:")
    print(" -> ".join(f"{stage} {n:,}" for stage, n in toy.FUNNEL.items()))
    eligible = toy.FUNNEL["eligibility"]
    print(
        f"Even after eligibility, the accurate model would need "
        f"{scoring_seconds(eligible, 0.1):.0f} s for {eligible:,} titles."
    )

    log = heron()
    data, split = heron_split(log)
    n = split.train.n_items
    cutoff = TEST_DAY * 24
    users = np.arange(split.train.n_users)
    q = make_queries(split.train, users, cutoff)

    # Three cheap sources. Each one is computed for all members at once and then looked up.
    neighbors = ItemKNN().fit(split.train).score_queries(q)
    tower = TwoTowerRecommender(epochs=epochs(3)).fit(split.train).score_queries(q)
    popular = Popularity().fit(split.train).score_queries(q)
    seen = split.seen_mask()

    released = log.items["release_day"].to_numpy() * 24 <= cutoff
    kids = log.users["kids_profile"].to_numpy(bool)
    mature = log.items["mature"].to_numpy(bool)

    def eligible(u: int) -> np.ndarray:
        return released & ~(kids[u] & mature) & ~seen[u]

    def standardize(x: np.ndarray) -> np.ndarray:
        return (x - x.mean()) / (x.std() + 1e-9)

    def ranker(u: int, items: np.ndarray) -> np.ndarray:
        # A stand-in for a heavy model: a blend of the two signals. Part 3 trains a real one.
        return standardize(neighbors[u, items]) + standardize(tower[u, items])

    def build(quota: int, diversity: float) -> Funnel:
        return Funnel(
            eligibility=eligible,
            sources={
                "similar to history": (lambda u: neighbors[u], quota),
                "two-tower": (lambda u: tower[u], quota),
                "popular now": (lambda u: popular[u], quota // 2),
            },
            ranker=ranker,
            item_vectors=split.train.items.content_matrix,
            series=log.items["series_id"].to_numpy(),
            n_rank=60,
            n_final=20,
            diversity=diversity,
        )

    section("2. One request: Toby, at the test cutoff")
    trace = build(80, 0.3).run(0)
    print(
        f"catalog {n:,} -> eligible {len(trace.eligible):,} -> retrieved {len(trace.retrieved)}"
        f" -> ranked {len(trace.ranked)} -> shown {len(trace.final)}"
    )
    shown = log.items.loc[trace.final[:5], ["title", "genre", "topic", "format"]]
    print(table(shown))

    section("3. Where was the chosen title lost?")
    # One session per member: the first new title played in the test week.
    targets = split.targets()
    sample = sorted(targets)
    first = [int(targets[u][0]) for u in sample]
    rows = []
    for quota, diversity in ((20, 0.3), (80, 0.3), (200, 0.3), (80, 0.0)):
        funnel = build(quota, diversity)
        traces = [funnel.run(u) for u in sample]
        report = loss_report(traces, first)
        size = np.mean([len(t.retrieved) for t in traces])
        rows.append({"titles retrieved": f"{size:.0f}", "diversity": diversity, **report})
    print(f"{len(sample):,} sessions, share of chosen titles lost at each stage:\n")
    text = table(rows)
    print(text)
    print(
        "\nA stage can only lose titles, so 1 - eligibility - retrieval is a ceiling for any ranker."
        "\nHere the ranker reuses the retrieval scores, so extra titles only move the loss to ranking."
        "\nWith a better ranker, the same extra titles would be worth more."
    )
    assert all(abs(sum(r[s] for s in STAGES) - 1) < 1e-9 for r in rows)
    save("part1_funnel.md", "# Part 1: share of chosen titles lost at each stage\n\n" + text)


if __name__ == "__main__":
    main()
