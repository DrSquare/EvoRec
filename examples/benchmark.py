"""Every generation of recommender on the same holdout, catalog, and K.

    python examples/benchmark.py --dataset heron
    python examples/benchmark.py --dataset ml-100k --path /path/to/ml-100k

One repeat takes 6 to 8 minutes per dataset on two CPU cores. The published tables use
--repeats 3. On Heron, each repeat is a new simulated log with a new model seed. On MovieLens there
is only one log, so a repeat changes the model seed. Settings were chosen on a validation period
of the first log with examples/tune.py.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from _common import (
    END_DAY,
    RESULTS,
    SMALL,
    TEST_DAY,
    fresh_row,
    heron,
    heron_split,
    interval,
    pool,
    save,
    section,
    table,
)
from evorec.benchmark import Popularity, cohort_table, evaluate, heron_eligibility
from evorec.cf import ContinueWatching, ItemKNN
from evorec.data import load_movielens_100k, per_user_split
from evorec.llm_ranker import LLMRanker
from evorec.mf import BPRMF, ImplicitALS
from evorec.semantic_id import GenerativeRetriever
from evorec.sequence import EventModel
from evorec.serving import cluster_mean_ci, evaluate_at_cache_age
from evorec.two_tower import TwoTowerRecommender


def rule(n_neighbors: int = 200) -> ContinueWatching:
    return ContinueWatching(ItemKNN(n_neighbors))


# name -> (part of the series, class, settings on Heron, settings on MovieLens-100K)
# These are the winners in results/tuning_*.md. On Heron, two choices were ties within 0.001 NDCG@10.
# They went to the simpler setting: temperature 0.1 and the next-title objective.
MODELS = {
    "popularity": (2, Popularity, dict(window_days=14), dict(window_days=None)),
    "item-to-item CF": (2, ItemKNN, dict(n_neighbors=200), dict(n_neighbors=50)),
    "item-to-item + rule": (1, rule, {}, None),  # MovieLens has no series
    "implicit MF": (2, ImplicitALS, dict(n_factors=16), dict(n_factors=32)),
    "BPR": (2, BPRMF, dict(n_factors=64, l2=0.03), dict(n_factors=64, l2=0.01)),
    "two-tower": (3, TwoTowerRecommender, dict(epochs=3), dict(epochs=3)),
    "event model": (4, EventModel, dict(epochs=20), dict(epochs=40)),
    "semantic IDs": (4, GenerativeRetriever, dict(n_codes=32), dict(n_codes=16)),
    "LLM-style ranker": (
        5,
        LLMRanker,
        dict(phase1_epochs=0, phase2_epochs=24),
        dict(phase1_epochs=4, phase2_epochs=24),
    ),
}
NO_SEED = ("popularity", "item-to-item CF", "item-to-item + rule")
BASE, RULE = "item-to-item CF", "item-to-item + rule"


def build(name: str, on_heron: bool, seed: int):
    _, cls, on_h, on_ml = MODELS[name]
    kw = dict(on_h if on_heron else on_ml)
    if name not in NO_SEED:
        kw["seed"] = seed
    if SMALL:
        kw.update({k: min(v, 1) for k, v in kw.items() if k.endswith("epochs")})
        if cls is GenerativeRetriever:
            kw["epochs"] = 1
    return cls(**kw)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dataset", choices=["heron", "ml-100k"], default="heron")
    p.add_argument("--path", help="folder with the MovieLens-100K files")
    p.add_argument("--repeats", type=int, default=1)
    a = p.parse_args()
    on_heron = a.dataset == "heron"
    if not on_heron and not a.path:
        p.error("--dataset ml-100k needs --path")

    names = [n for n, m in MODELS.items() if on_heron or m[3] is not None]
    batch: dict[str, list[pd.DataFrame]] = {n: [] for n in names}
    extra: dict[str, list[dict]] = {n: [] for n in names}
    cells, fresh = [], {n: [] for n in names}
    ml = None if on_heron else per_user_split(load_movielens_100k(a.path))
    for k in range(a.repeats):
        if on_heron:
            log = heron(k)
            data, split = heron_split(log)
            eligible = heron_eligibility(log, END_DAY * 24)
        else:
            split, eligible = ml, None
        for name in names:
            start = time.time()
            model = build(name, on_heron, seed=k).fit(split.train)
            res = evaluate(name, model, split, eligible=eligible)
            # On Heron, members of different logs are different people. On MovieLens they are not.
            shift = k * 1_000_000 if on_heron else 0
            batch[name].append(res.per_user.assign(user=res.per_user["user"] + shift, repeat=k))
            extra[name].append(res.extra)
            cells.append(cohort_table(res))
            if on_heron and name != "semantic IDs":  # one beam search per play is slow on a CPU
                fresh[name].append(evaluate_at_cache_age(model, data, TEST_DAY * 24, 0.0, eligible))
            print(
                f"  repeat {k}  {name:20s} NDCG@10 {res.per_user['ndcg'].mean():.4f}  "
                f"{time.time() - start:5.0f} s",
                flush=True,
            )

    def member_mean(name: str) -> pd.DataFrame:
        cols = ["user", "ndcg", "recall", "mrr"]
        return pd.concat([d[cols] for d in batch[name]]).groupby("user").mean()

    base = member_mean(BASE)
    rows, flat = [], []
    for name in names:
        m = member_mean(name)
        user = m.index.to_numpy()
        mean, lo, hi = cluster_mean_ci(m["ndcg"].to_numpy(), user)
        more = pd.DataFrame(extra[name]).mean()
        each = ", ".join(f"{d['ndcg'].mean():.3f}" for d in batch[name])
        rows.append(
            {
                "part": MODELS[name][0],
                "model": name,
                "NDCG@10": f"{mean:.3f} ({lo:.3f} to {hi:.3f})",
                "minus item-to-item CF": interval(
                    (m["ndcg"] - base["ndcg"]).to_numpy(), user, sign=True
                ),
                "each repeat": each,
                "Recall@10": m["recall"].mean(),
                "MRR": m["mrr"].mean(),
                "coverage": more["coverage"],
                "diversity": more["diversity"],
            }
        )
        flat.append(dict(part=MODELS[name][0], model=name, value=mean, lo=lo, hi=hi))

    if on_heron:
        protocol = (
            "Train on days 0 to 34. One list per member at the cutoff, scored on days 35 to 41. "
            f"Repeats: {a.repeats}, each with a new simulated log and model seed."
        )
    else:
        protocol = (
            "Ratings of 4 or 5. The last 20% of each member's ratings are held out. "
            f"Repeats: {a.repeats} model seeds on the same log."
        )
    text = [f"# Benchmark, {a.dataset}", protocol, "## Batch lists", table(rows)]
    section("Batch lists")
    print(text[-1])

    if on_heron:
        pooled = {n: pool(r) for n, r in fresh.items() if r}
        rows = [
            {
                "model": n,
                **fresh_row(r, pooled[RULE]),
                "difference on each log": ", ".join(
                    f"{x['mrr'].mean() - y['mrr'].mean():+.3f}"
                    for x, y in zip(fresh[n], fresh[RULE])
                ),
            }
            for n, r in pooled.items()
        ]
        share = pooled[RULE]["next_episode"].mean()
        text += [
            "## Fresh lists",
            "MRR of the next new title when the list is computed at the request. "
            f"{share:.1%} of these plays are the next episode of the previous title. The rule puts "
            "that episode first and is otherwise item-to-item CF. MF and BPR keep the member vector "
            "from the cutoff.",
            table(rows),
        ]
        section("Fresh lists")
        print(text[-2] + "\n\n" + text[-1])
        fresh_flat = []
        for n, r in pooled.items():
            for part, k in (
                ("all", np.ones(len(r["mrr"]), bool)),
                ("next episode", r["next_episode"]),
                ("other", ~r["next_episode"]),
            ):
                if k.any():
                    mean, lo, hi = cluster_mean_ci(r["mrr"][k], r["user"][k])
                    fresh_flat.append(dict(model=n, plays=part, value=mean, lo=lo, hi=hi))

        c = pd.concat(cells)
        c["hits"] = c["recall"].fillna(0) * c["targets"]
        g = c.groupby(["model", "member", "title"])[["hits", "targets"]].sum().reset_index()
        g["recall"] = g["hits"] / g["targets"]
        g["cell"] = g["member"] + " member, " + g["title"] + " title"
        wide = g.pivot(index="model", columns="cell", values="recall").reindex(names).reset_index()
        n = g[g["model"] == BASE].set_index("cell")["targets"]
        text += [
            "## Recall@10 by cohort, batch lists",
            table(wide),
            "Held-out plays per cell: " + ", ".join(f"{k} {int(v):,}" for k, v in n.items()) + ".",
        ]
        section("Recall@10 by cohort, batch lists")
        print(text[-2] + "\n\n" + text[-1])

    save(f"benchmark_{a.dataset}.md", "\n\n".join(text))
    if not SMALL:
        pd.DataFrame(flat).round(5).to_csv(RESULTS / f"benchmark_{a.dataset}.csv", index=False)
        if on_heron:
            out = RESULTS / "benchmark_heron_fresh.csv"
            pd.DataFrame(fresh_flat).round(5).to_csv(out, index=False)


if __name__ == "__main__":
    main()
