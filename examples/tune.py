"""Choose settings on the validation week. The test week is never touched here.

    python examples/tune.py --dataset heron
    python examples/tune.py --dataset ml-100k --path /path/to/ml-100k

Every model gets a small grid of similar size, including the simple ones (Part 2, Section 7,
point 4). The winners are written into MODELS in benchmark.py by hand.
"""

from __future__ import annotations

import argparse
import time

from _common import END_DAY, TEST_DAY, epochs, heron, heron_split, save, table
from evorec.benchmark import Popularity, evaluate, heron_eligibility
from evorec.cf import ItemKNN
from evorec.data import load_movielens_100k
from evorec.data.splits import per_user_split
from evorec.llm_ranker import LLMRanker
from evorec.mf import BPRMF, ImplicitALS
from evorec.semantic_id import GenerativeRetriever
from evorec.sequence import EventModel
from evorec.two_tower import TwoTowerRecommender

GRID = [
    ("popularity", Popularity, [dict(window_days=w) for w in (3, 7, 14, None)]),
    ("item CF", ItemKNN, [dict(n_neighbors=n, shrinkage=s) for n in (50, 200) for s in (10, 50)]),
    ("implicit MF", ImplicitALS, [dict(n_factors=f, l2=r) for f in (16, 32) for r in (5, 20)]),
    ("BPR", BPRMF, [dict(n_factors=f, l2=r) for f in (16, 64) for r in (0.01, 0.03)]),
    (
        "two-tower",
        TwoTowerRecommender,
        [dict(epochs=e, temperature=t) for e in (3, 10) for t in (0.1, 0.2)],
    ),
    (
        "event model",
        EventModel,
        [dict(epochs=e, half_life=h) for e in (20, 40) for h in (None, 24.0)],
    ),
    (
        "semantic IDs",
        GenerativeRetriever,
        [dict(epochs=e, n_codes=c) for e in (15, 30) for c in (16, 32)],
    ),
    (
        "LLM ranker",
        LLMRanker,
        [dict(phase1_epochs=a, phase2_epochs=b) for a in (0, 4) for b in (12, 24)],
    ),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dataset", choices=["heron", "ml-100k"], default="heron")
    p.add_argument("--path", help="folder with the MovieLens-100K files")
    a = p.parse_args()
    if a.dataset == "heron":
        log = heron()
        _, split = heron_split(log, validation=True)
        eligible = heron_eligibility(log, TEST_DAY * 24)
        assert split.end < TEST_DAY * 24 < END_DAY * 24
    else:
        # The last 20% of each member's events are the test set. Validate on the 20% before it.
        split = per_user_split(per_user_split(load_movielens_100k(a.path)).train)
        eligible = None
    rows = []
    for name, cls, grid in GRID:
        for kw in grid:
            start = time.time()
            run = {**kw, "epochs": epochs(kw["epochs"])} if "epochs" in kw else kw
            r = evaluate(name, cls(**run).fit(split.train), split, eligible=eligible).summary()
            settings = ", ".join(f"{k}={v}" for k, v in kw.items())
            rows.append(
                dict(
                    model=name, settings=settings, ndcg=r["ndcg"], recall=r["recall"], mrr=r["mrr"]
                )
            )
            print(
                f"{name:14s}{settings:45s}{r['ndcg']:.4f}  {time.time() - start:5.0f} s", flush=True
            )
    text = f"# Validation results, {a.dataset}\n\nNDCG@10, Recall@10, and MRR on the validation period.\n\n"
    save(f"tuning_{a.dataset}.md", text + table(rows, 4))


if __name__ == "__main__":
    main()
