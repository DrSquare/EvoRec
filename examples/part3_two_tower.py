"""Part 3, Sections 1, 2, 4, and 7: two-tower retrieval and three ways to get it wrong.

python examples/part3_two_tower.py          (about 1 minute)
python examples/part3_two_tower.py --full   (searches 1,000,000 vectors, needs 2 GB of memory)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from _common import END_DAY, SMALL, TEST_DAY, epochs, heron, heron_split, save, section, table
from evorec.ann import IVFIndex, index_bytes
from evorec.benchmark import cohort_table, evaluate, heron_eligibility
from evorec.choice import logit_probabilities
from evorec.metrics import top_k
from evorec.serving import make_queries
from evorec.two_tower import TwoTowerRecommender


class Served:
    """A trained member tower with a separate title index and one extra number per title."""

    def __init__(self, user_model, item_vectors, offset=0.0):
        self.user_model, self.item_vectors, self.offset = user_model, item_vectors, offset

    def score_queries(self, q):
        return self.user_model.user_vectors(q) @ self.item_vectors.T + self.offset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true", help="use 1,000,000 vectors in the search demo")
    full = p.parse_args().full

    section("1. Temperature: scores 0.8, 0.5, 0.1")
    for t in (0.1, 0.5):
        print(f"T = {t}: " + ", ".join(f"{v:.1%}" for v in logit_probabilities([0.8, 0.5, 0.1], t)))

    section("2. The logQ correction in numbers")
    hit, niche = 0.02, 0.0005
    print(f"a hit stands in for {1 / hit:,.0f} draws, a niche documentary for {1 / niche:,.0f}")
    print(f"left on at serving time, the niche title gains {np.log(hit / niche):.1f} logit points")

    log = heron()
    data, split = heron_split(log)
    eligible = heron_eligibility(log, END_DAY * 24)
    e = epochs(3)

    def fit(**kw) -> TwoTowerRecommender:
        return TwoTowerRecommender(**{"epochs": e, **kw}).fit(split.train)

    base, lift = fit(), fit(log_q=None)
    share = np.maximum(split.train.popularity(), 1) / len(split.train)
    add_back = np.log(share) * base.temperature
    variants = {
        "IDs only (collaborative)": fit(features="id"),
        "metadata only (content)": fit(features="content"),
        "both (hybrid)": base,
        "hybrid, logQ estimated from the stream": fit(log_q="stream"),
        "hybrid, copies of the positive masked": fit(mask_duplicates=True),
        "hybrid, no logQ in training": lift,
        "hybrid, no logQ in training, added back at serving": Served(
            lift, lift.item_index(), add_back
        ),
        "hybrid, logQ in training and subtracted again at serving": Served(
            base, base.item_index(), -add_back
        ),
        "hybrid, title index from an older training": Served(fit(seed=1), base.item_index()),
    }

    section("3. One architecture, three families, and three mistakes")
    rows = []
    for name, model in variants.items():
        res = evaluate(name, model, split, eligible=eligible)
        s, c = res.summary(), cohort_table(res)
        new = c[(c["member"] == "existing") & (c["title"] == "new")]["recall"]
        rows.append(
            {
                "two-tower model": name,
                "NDCG@10": s["ndcg"],
                "95% interval": f"{s['ndcg_lo']:.3f} to {s['ndcg_hi']:.3f}",
                "Recall@10, new titles": float(new.iloc[0]) if len(new) else np.nan,
                "novelty (bits)": s["novelty"],
            }
        )
    text = table(rows)
    print(text)
    print(
        "Without logQ, the model learns lift: the probability of a play divided by the popularity"
        "\nof the title. Adding T log q back at serving turns lift into a probability again."
        "\nThe stream estimator measures the chance that a title is in the batch. The correction needs"
        "\nthe expected number of copies, and the largest hits appear about 5 times in a batch of 512."
        "\nWith millions of titles, the two are nearly the same. With 1,000 titles, they are not."
    )

    section("4. Harbor Lights on its release day")
    lights = int(log.items.index[log.items["title"] == "Harbor Lights"][0])
    plays = split.train.popularity()[lights]
    q = make_queries(split.train, np.arange(split.train.n_users), TEST_DAY * 24, END_DAY * 24)
    print(f"plays before the cutoff: {plays:.0f}")
    ranks = []
    for name in ("IDs only (collaborative)", "both (hybrid)"):
        s = variants[name].score_queries(q.take(np.array([0])))[0]
        s = np.where(split.seen_mask()[0], -np.inf, s)
        ranks.append((name, int((s > s[lights]).sum()) + 1))
        print(f"rank for Toby, {name}: {ranks[-1][1]} of {len(s):,}")
    print("With IDs only, every title without a play gets the same score, whatever it is about.")

    section("5. Approximate search")
    n = 1_000_000 if full else 5_000 if SMALL else 100_000
    print(f"index of 1,000,000 titles x 128 floats: {index_bytes(1_000_000, 128) / 1e6:.0f} MB")
    # Title vectors in production are clustered. Mimic that around 200 centers.
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(200, 128)).astype(np.float32)
    v = centers[rng.integers(0, 200, n)] + 0.7 * rng.normal(size=(n, 128)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    queries = v[rng.integers(0, n, 50)] + 0.05 * rng.normal(size=(50, 128)).astype(np.float32)
    k = 500
    start = time.perf_counter()
    exact = [top_k(v @ x, k)[0] for x in queries]
    ms = (time.perf_counter() - start) / len(queries) * 1000
    ann_rows = [{"search": "exact", "recall@500": 1.0, "ms per query": ms}]
    index = IVFIndex(n_clusters=200).build(v)
    for probe in (1, 4, 16):
        start = time.perf_counter()
        found = [index.search(x, k, probe) for x in queries]
        ms = (time.perf_counter() - start) / len(queries) * 1000
        recall = np.mean([len(np.intersect1d(a, b)) / k for a, b in zip(exact, found)])
        ann_rows.append(
            {"search": f"{probe} of 200 clusters", "recall@500": recall, "ms per query": ms}
        )
    print(f"{n:,} vectors on this machine:")
    print(table(ann_rows, 2))
    print("The gain grows with the catalog, and it depends on how clustered the vectors are.")
    save("part3_two_tower.md", "# Part 3: two-tower variants on the Heron test week\n\n" + text)


if __name__ == "__main__":
    main()
