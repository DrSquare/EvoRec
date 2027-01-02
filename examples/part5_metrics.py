"""Part 5, Section 4: one metric for each stage, and a shortcut to avoid.

python examples/part5_metrics.py        (about 30 seconds)
"""

from __future__ import annotations

import numpy as np

from _common import END_DAY, epochs, heron, heron_split, save, section, table
from evorec.benchmark import Popularity, evaluate, heron_eligibility
from evorec.cf import ItemKNN
from evorec.metrics import (
    ndcg_at_k,
    precision_at_k,
    rank_of,
    recall_at_k,
    reciprocal_rank,
    sampled_rank_of,
    top_k,
)
from evorec.mf import BPRMF, ImplicitALS
from evorec.serving import make_queries
from evorec.two_tower import TwoTowerRecommender


def sampled_metric_table(ranks: dict[str, np.ndarray], n_items: int, n_neg: int, seed=0):
    """Average metric at the true rank, and at the rank among ``n_neg`` random negatives."""
    rng = np.random.default_rng(seed)
    rows = []
    for name, rank in ranks.items():
        # Each negative beats the target with probability (rank - 1) / (n_items - 1).
        s = 1 + rng.hypergeometric(rank - 1, n_items - rank, n_neg, (400, len(rank)))
        rows.append(
            {
                "recommender": name,
                "Recall@10, full": float((rank <= 10).mean()),
                f"Recall@10, {n_neg} negatives": float((s <= 10).mean()),
                "MRR, full": float((1 / rank).mean()),
                f"MRR, {n_neg} negatives": float((1 / s).mean()),
            }
        )
    return rows


def main() -> None:
    section("1. Retrieval and ranking metrics by hand")
    liked = list(range(20))
    shown = [0, 1, 2, 3, 4, 5, 100, 101, 102, 103]
    print(
        f"Precision@10 {precision_at_k(shown, liked, 10):.2f}, Recall@10 {recall_at_k(shown, liked, 10):.2f}"
    )
    hits = [1, 2]
    lists = {
        "A (hits in slots 1 and 2)": [1, 2, 7, 8, 9],
        "B (hits in slots 4 and 5)": [7, 8, 9, 1, 2],
    }
    print(
        table(
            [
                {
                    "list": name,
                    "Precision@5": precision_at_k(x, hits, 5),
                    "NDCG@5": ndcg_at_k(x, hits, 5),
                    "reciprocal rank": reciprocal_rank(x, hits),
                }
                for name, x in lists.items()
            ],
            2,
        )
    )

    section("2. Sampled metrics can reverse the order")
    # 100 test cases on 10,000 titles. "Steady" is never bad and never great. "Sharp" finds a
    # few titles at the very top and misses the rest.
    n = 10_000
    steady = np.full(100, 300)
    sharp = np.r_[np.full(10, 2), np.full(90, 5000)]
    rows = sampled_metric_table({"steady": steady, "sharp": sharp}, n, 100)
    text = table(rows)
    print(text)
    print("On the full catalog, sharp is the only one with a hit. With 100 negatives, steady wins.")

    section("3. The same models from Parts 2 and 3, full and sampled")
    log = heron()
    data, split = heron_split(log)
    eligible = heron_eligibility(log, END_DAY * 24)
    models = {
        "popularity": Popularity(),
        "item-to-item": ItemKNN(),
        "implicit MF": ImplicitALS(),
        "BPR": BPRMF(n_factors=64, n_epochs=epochs(60)),
        "two-tower": TwoTowerRecommender(epochs=epochs(3)),
    }
    targets = split.targets()
    users = np.array(sorted(targets))
    first = np.array([targets[u][0] for u in users])
    q = make_queries(split.train, users, split.cutoff, split.end)
    seen = split.seen_mask()[users]
    rng = np.random.default_rng(0)
    real, results = [], {}
    for name, m in models.items():
        m.fit(split.train)
        results[name] = evaluate(name, m, split, eligible=eligible)
        s = np.where(seen | ~eligible[users], -np.inf, m.score_queries(q))
        full = rank_of(s, first)
        few = sampled_rank_of(s, first, 100, rng)
        real.append(
            {
                "model": name,
                "Recall@10, full": float((top_k(s, 10) == first[:, None]).any(1).mean()),
                "Recall@10, 100 negatives": float((few <= 10).mean()),
                "MRR, full": float((1 / full).mean()),
                "MRR, 100 negatives": float((1 / few).mean()),
            }
        )
    print(table(real))
    print(
        "The sampled numbers are several times larger, so never compare one with a full-catalog score."
        "\nThe four personalized models are close on both measures. Their order here is mostly noise."
    )

    section("4. The final list: relevance is only one part")
    final = [
        {
            "model": name,
            "NDCG@10": r.summary()["ndcg"],
            "diversity": r.extra["diversity"],
            "novelty (bits)": r.extra["novelty"],
            "catalog coverage": r.extra["coverage"],
        }
        for name, r in results.items()
    ]
    print(table(final))
    save(
        "part5_metrics.md",
        "# Part 5: full and sampled metrics\n\n## Constructed example\n\n"
        + text
        + "\n\n## Models on the Heron test week\n\n"
        + table(real)
        + "\n\n## Beyond relevance\n\n"
        + table(final),
    )


if __name__ == "__main__":
    main()
