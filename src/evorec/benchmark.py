"""One holdout, one eligible catalog, one K for every model (Part 5, Sections 4 and 8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from .data.interactions import Interactions
from .data.splits import Split
from .metrics import bootstrap_ci, catalog_coverage, intra_list_diversity, novelty, top_k
from .serving import Queries, hide_unavailable, make_queries


class Recommender(Protocol):
    def fit(self, train: Interactions) -> Recommender: ...

    def score_queries(self, q: Queries) -> np.ndarray:
        """One finite score per request and title, using only what ``q`` says was known."""
        ...


class Popularity:
    """Plays per title over the last ``window_days``. The baseline that must be beaten."""

    def __init__(self, window_days: float | None = 14):
        self.window_days = window_days

    def fit(self, train: Interactions) -> Popularity:
        recent = np.ones(len(train), bool)
        if self.window_days is not None:
            recent = train.ts >= train.ts.max() - 24 * self.window_days
        self.count = np.bincount(train.item[recent], minlength=train.n_items).astype(float)
        return self

    def score_queries(self, q: Queries) -> np.ndarray:
        return np.tile(self.count, (len(q), 1))


@dataclass
class Result:
    """``per_user`` has one row per member, which is the unit for confidence intervals.

    ``lists`` holds the recommended titles, best first. A member with fewer than k candidates gets
    a shorter list, and its empty places are -1.
    """

    name: str
    per_user: pd.DataFrame
    lists: np.ndarray
    extra: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict[str, float]:
        m = self.per_user[["ndcg", "recall", "mrr"]].mean().to_dict()
        lo, hi = bootstrap_ci(self.per_user["ndcg"].to_numpy())
        return {"model": self.name, **m, "ndcg_lo": lo, "ndcg_hi": hi, **self.extra}


def evaluate(
    name: str,
    model: Recommender,
    split: Split,
    k: int = 10,
    eligible: np.ndarray | None = None,
    batch: int = 512,
) -> Result:
    """Rank the full eligible catalog for every member with a target, seen titles excluded.

    This is batch serving: one list per member, computed at the cutoff and used for the whole
    test window. ``serving.evaluate_at_cache_age`` covers fresh lists.

    eligible: optional members x titles mask (licensing, maturity). Titles released after the
              test window are always hidden, see ``serving.hide_unavailable``.

    MRR here is over the full ranking. Recall is the share of all held-out titles found in the
    top k. New titles stay in the catalog for every model, including the ones that cannot score
    them, so that nobody is graded on an easier candidate set.
    """
    targets = split.targets()
    users = np.array(sorted(targets))
    seen = split.seen_mask()
    cold_item, cold_user = split.cold_items(), split.cold_users()
    discount = 1 / np.log2(np.arange(2, k + 2))
    rows, lists = [], []
    for part in np.array_split(users, len(users) // batch + 1):
        q = make_queries(split.train, part, split.as_of(part), split.end)
        s = np.asarray(model.score_queries(q), dtype=float)
        if s.shape != (len(part), split.train.n_items) or np.isnan(s).any():
            raise ValueError(f"{name}: expected finite scores of shape members x titles")
        s = hide_unavailable(s, q, eligible)
        s[seen[part]] = -np.inf
        top = top_k(s, k)
        # With fewer than k candidates, top_k goes on with hidden titles. Leave those places empty.
        top[~np.isfinite(np.take_along_axis(s, top, 1))] = -1
        lists.append(top)
        for r, u in enumerate(part):
            y = targets[u]
            hit = np.isin(top[r], y)  # -1 never matches
            cold = cold_item[top[r]] & (top[r] >= 0)
            # Rank of each target. Ties count half, so a constant scorer gets no free credit.
            row = s[r]
            better = (row[None] > row[y][:, None]).sum(1)
            tied = (row[None] == row[y][:, None]).sum(1) - 1
            rank = 1 + better + 0.5 * tied
            rows.append(
                dict(
                    user=u,
                    ndcg=(hit * discount[: len(hit)]).sum() / discount[: min(k, len(y))].sum(),
                    recall=hit.sum() / len(y),
                    mrr=np.where(np.isfinite(row[y]), 1 / rank, 0.0).max(),
                    new_member=bool(cold_user[u]),
                    n_old=int((~cold_item[y]).sum()),
                    n_new=int(cold_item[y].sum()),
                    hit_old=int((hit & ~cold).sum()),
                    hit_new=int((hit & cold).sum()),
                )
            )
    top = np.concatenate(lists)
    pop = split.train.popularity()
    content = split.train.items.content_matrix
    shown = [t[t >= 0] for t in top]
    diversity = [intra_list_diversity(t, content) for t in shown if len(t) > 1]
    surprise = [novelty(t, pop) for t in shown if len(t)]
    extra = {
        "coverage": catalog_coverage(np.concatenate(shown), split.train.n_items),
        "diversity": float(np.mean(diversity)) if diversity else np.nan,
        "novelty": float(np.mean(surprise)) if surprise else np.nan,
    }
    return Result(name, pd.DataFrame(rows), top, extra)


def cohort_table(result: Result) -> pd.DataFrame:
    """Recall in four cells: new and existing members by new and existing titles."""
    d = result.per_user
    out = []
    for new_member, g in d.groupby("new_member"):
        for kind in ("old", "new"):
            n = g[f"n_{kind}"].sum()
            out.append(
                dict(
                    model=result.name,
                    member="new" if new_member else "existing",
                    title="new" if kind == "new" else "existing",
                    targets=int(n),
                    recall=g[f"hit_{kind}"].sum() / n if n else np.nan,
                )
            )
    return pd.DataFrame(out)


def heron_eligibility(log, until: float) -> np.ndarray:
    """Members x titles mask: released before hour ``until`` and allowed for the profile.

    Pass the end of the test window. Titles that arrive during the test then stay in the catalog
    for every model, including the ones that have no way to score them.
    """
    released = log.items["release_day"].to_numpy() * 24 < until
    kids = log.users["kids_profile"].to_numpy(bool)
    return released[None] & ~(kids[:, None] & log.items["mature"].to_numpy(bool)[None])
