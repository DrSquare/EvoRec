"""Part 3, Section 5: rank inside a request, and be careful with logged positions.

    python examples/part3_ranking.py        (about 30 seconds)

The retriever is trained on days 0 to 20, the ranker on requests from days 21 to 34, and the test
uses requests from days 35 to 41. If the retriever had seen the ranker's plays, its similarity
would carry the label.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from _common import TEST_DAY, epochs, heron, save, section, table
from evorec.data import from_heron
from evorec.ranking import build_rows, fit_ranker, grouped_ndcg, predict
from evorec.serving import cluster_mean_ci, make_queries
from evorec.two_tower import TwoTowerRecommender

RETRIEVER_DAY = 21


def calibration(rows, score: np.ndarray, bins: int = 5) -> str:
    """Fit an isotonic map on the first half of the test requests, check it on the second half."""
    play = (rows.y > 0).astype(float)
    half = len(play) // 2
    fitted = IsotonicRegression(out_of_bounds="clip").fit(score[:half], play[:half])
    s, y, p = score[half:], play[half:], fitted.predict(score[half:])
    cut = np.quantile(s, np.linspace(0, 1, bins + 1)[1:-1])
    which = np.searchsorted(cut, s)
    return table(
        [
            {
                "score group": f"{b + 1} of {bins}",
                "raw score": s[which == b].mean(),
                "calibrated": p[which == b].mean(),
                "observed play rate": y[which == b].mean(),
            }
            for b in range(bins)
        ]
    )


def main() -> None:
    log = heron()
    data = from_heron(log, break_at=[RETRIEVER_DAY * 24, TEST_DAY * 24])
    early = data.subset(data.ts < RETRIEVER_DAY * 24)
    tower = TwoTowerRecommender(epochs=epochs(3)).fit(early)
    q = make_queries(early, np.arange(early.n_users), RETRIEVER_DAY * 24)
    similarity = tower.score_queries(q)

    r = log.requests
    train = build_rows(
        log, r[(r["ts"] >= RETRIEVER_DAY * 24) & (r["ts"] < TEST_DAY * 24)], similarity
    )
    test = build_rows(log, r[r["ts"] >= TEST_DAY * 24], similarity)
    print(f"{len(train.group):,} training requests, {len(test.group):,} test requests of 20 titles")

    trees = epochs(200)
    models = {
        "LambdaRank, request groups": fit_ranker(train, "lambdarank", n_estimators=trees),
        "classifier, pooled rows": fit_ranker(train, "binary", n_estimators=trees),
        "LambdaRank + logged position": fit_ranker(train, "lambdarank", True, n_estimators=trees),
    }
    scores = {
        "random order": np.random.default_rng(0).random(len(test.frame)),
        "order that Heron showed": -test.frame["position"].to_numpy(float),
        "popularity, last 7 days": test.frame["popularity_7d"].to_numpy(),
        "two-tower similarity": test.frame["similarity"].to_numpy(),
        **{name: predict(m, test.frame) for name, m in models.items()},
    }
    random_slate = test.frame["explore"].to_numpy()[:: log.config.slate_size]
    member = test.frame["user_id"].to_numpy()[:: log.config.slate_size]

    def member_interval(ndcg: np.ndarray) -> tuple[float, float]:
        """Interval for random slates. Requests of one member are not independent."""
        ok = random_slate & np.isfinite(ndcg)
        return cluster_mean_ci(ndcg[ok], member[ok])[1:]

    rows, per_request = [], {}
    for name, s in scores.items():
        ndcg = grouped_ndcg(test, s)
        per_request[name] = ndcg[random_slate]
        lo, hi = member_interval(ndcg)
        rows.append(
            {
                "ranker": name,
                "NDCG@10, logged slates": np.nanmean(ndcg),
                "NDCG@10, random slates": np.nanmean(ndcg[random_slate]),
                "95% interval": f"{lo:.3f} to {hi:.3f}",
            }
        )
    section("NDCG@10 inside each request")
    text = table(rows)
    print(text)
    n = np.isfinite(per_request["two-tower similarity"]).sum()
    a, b = per_request["LambdaRank, request groups"], per_request["classifier, pooled rows"]
    both = np.full(len(random_slate), np.nan)
    both[random_slate] = a - b
    lo, hi = member_interval(both)
    note = (
        f"\nLambdaRank minus classifier on random slates: {np.nanmean(a - b):+.3f} "
        f"(95% interval {lo:+.3f} to {hi:+.3f}, {n:,} requests with a play)."
        "\n\nHeron's own order looks strong on both columns. On random slates it has no information,"
        " so its score there is position bias alone: members play what sits at the top. This is why"
        " the logged order must never be used as evidence that the old ranker was good, and why a"
        " small share of random slates is worth its cost."
    )
    print(note)

    section("A ranking score is not a probability")
    cal = calibration(test, scores["LambdaRank, request groups"])
    print(cal)
    print("Calibrate only if you need the number itself, e.g., to mix ads and titles in one list.")
    save(
        "part3_ranking.md",
        "# Part 3: ranking 20 titles per request\n\n"
        + text
        + "\n"
        + note
        + "\n\n## Calibration of the LambdaRank score\n\n"
        + cal,
    )


if __name__ == "__main__":
    main()
