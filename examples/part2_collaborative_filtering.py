"""Part 2, Sections 2 to 5: ratings, neighbors, item-to-item, and time.

python examples/part2_collaborative_filtering.py        (about 20 seconds)
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from _common import END_DAY, TEST_DAY, heron, heron_split, save, section, table
from evorec import toy
from evorec.benchmark import evaluate, heron_eligibility
from evorec.cf import ItemKNN, pearson, user_based_scores
from evorec.data import Split, from_heron, point_in_time_mean


def main() -> None:
    r = toy.RATINGS
    section("1. Twenty-six ratings")
    print(f"filled cells: {np.isfinite(r).sum()} of {r.size}, blank share {np.isnan(r).mean():.0%}")

    section("2. Toby's neighbors (failure 1: a similarity says nothing about its evidence)")
    rows = []
    for u, name in enumerate(toy.MEMBERS):
        if u != toy.TOBY:
            s = pearson(r[toy.TOBY], r[u])
            keep = s.support >= 3 and s.value > 0
            value = "undefined" if np.isnan(s.value) else f"{s.value:.3f}"
            rows.append(dict(member=name, pearson=value, shared=s.support, used=keep))
    print(table(rows))

    section("3. What should Toby watch tonight?")
    plain, _ = user_based_scores(r, toy.TOBY)
    centered, _ = user_based_scores(r, toy.TOBY, mean_center=True)
    print(
        table(
            [
                {"film": toy.FILMS[i], "weighted average": plain[i], "mean-centered": centered[i]}
                for i in np.argsort(-plain)
                if np.isfinite(plain[i])
            ],
            2,
        )
    )

    log = heron()
    data, split = heron_split(log)
    eligible = heron_eligibility(log, END_DAY * 24)

    section("4. Item-to-item on binary events (failure 2: averaging ones)")
    out = []
    for normalize in (False, True):
        model = ItemKNN(normalize=normalize, shrinkage=0).fit(split.train)
        res = evaluate("normalized" if normalize else "plain sum", model, split, eligible=eligible)
        hist = split.train.matrix()[:200]
        s = model.score_history(hist)
        spread = np.mean([row[row > 0].std() for row in s if (row > 0).any()])
        out.append(
            {"score": res.name, "std of nonzero scores": spread, "NDCG@10": res.summary()["ndcg"]}
        )
    print(table(out))
    print("The normalized version runs without an error, and every title gets exactly 1.0.")

    section("5. Leakage: a title average computed over the full log")
    # Task: will this play be finished? Feature: how often members finish this title.
    late = data.ts >= 7 * 24
    prior = data.finished[~late].mean()
    totals = np.bincount(data.item, data.finished, data.n_items) + 5 * prior
    full = totals / (np.bincount(data.item, minlength=data.n_items) + 5)
    asof = point_in_time_mean(data.item, data.ts, data.end, data.finished, prior)
    member_total = np.bincount(data.user, data.finished, data.n_users) + 5 * prior
    member_full = member_total / (np.bincount(data.user, minlength=data.n_users) + 5)
    member_asof = point_in_time_mean(data.user, data.ts, data.end, data.finished, prior)
    leak = roc_auc_score(data.finished[late], (full[data.item] + member_full[data.user])[late])
    honest = roc_auc_score(data.finished[late], (asof + member_asof)[late])
    print(f"AUC with full-log averages:      {leak:.3f}   (includes the outcome being predicted)")
    print(f"AUC with as-of-request averages: {honest:.3f}   (what production would see)")

    section("6. Random split versus temporal split")
    rng = np.random.default_rng(0)
    raw = from_heron(log)
    test_share = (raw.ts >= TEST_DAY * 24).mean()
    mask = rng.random(len(raw)) < test_share
    random_split = Split(raw.subset(~mask), raw.subset(mask), END_DAY * 24)
    rows = []
    for name, sp in (("random rows", random_split), ("last week", split)):
        res = evaluate(name, ItemKNN().fit(sp.train), sp, eligible=eligible).summary()
        rows.append(
            {
                "held out": name,
                "NDCG@10": res["ndcg"],
                "Recall@10": res["recall"],
                "MRR": res["mrr"],
            }
        )
    print(table(rows))
    print(
        "Same model and log. The random split trains on Sunday and predicts Saturday. Please note"
        "\nthat the two rows also differ in who is tested and in how many plays each member has."
    )
    text = "\n\n".join(
        [
            "# Part 2: collaborative filtering",
            "## Binary events: sum versus normalized average",
            table(out),
            "## Leakage in a title average (AUC for finishing a play)",
            table([{"full-log average": leak, "as of request": honest}]),
            "## Random split versus temporal split, same item-to-item model",
            table(rows),
        ]
    )
    save("part2_collaborative_filtering.md", text)


if __name__ == "__main__":
    main()
