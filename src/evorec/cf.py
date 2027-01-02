"""Collaborative filtering (Part 2, Sections 4 and 5)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .data.interactions import Interactions
from .serving import Queries


@dataclass(frozen=True)
class Similarity:
    """A similarity never travels without the number of shared titles behind it."""

    value: float  # NaN when undefined
    support: int


def pearson(a: np.ndarray, b: np.ndarray) -> Similarity:
    """Pearson correlation over the titles that both members rated."""
    both = ~np.isnan(a) & ~np.isnan(b)
    n = int(both.sum())
    if n < 2:
        return Similarity(np.nan, n)
    x, y = a[both] - a[both].mean(), b[both] - b[both].mean()
    denom = np.sqrt((x @ x) * (y @ y))
    return Similarity(float(x @ y / denom) if denom > 0 else np.nan, n)


def shrink(sim: Similarity, strength: float) -> float:
    """Pull a similarity toward zero when the overlap is small: value * n / (n + strength)."""
    return sim.value * sim.support / (sim.support + strength)


def user_based_scores(
    ratings: np.ndarray,
    user: int,
    min_support: int = 3,
    shrinkage: float = 0.0,
    mean_center: bool = False,
) -> tuple[np.ndarray, dict[int, Similarity]]:
    """Predict the blanks of one member from neighbors with a positive similarity.

    Returns the predictions (NaN where the member already has a rating or no neighbor rated the
    title) and the neighbors that were kept.
    """
    sims = {v: pearson(ratings[user], ratings[v]) for v in range(len(ratings)) if v != user}
    kept = {v: s for v, s in sims.items() if s.support >= min_support and s.value > 0}
    scores = np.full(ratings.shape[1], np.nan)
    if not kept:
        return scores, kept
    idx = np.array(list(kept))
    w = np.array([shrink(kept[v], shrinkage) for v in idx])
    r = ratings[idx]
    if mean_center:
        r = r - np.nanmean(r, axis=1, keepdims=True)
    rated = ~np.isnan(r)
    weight = (w[:, None] * rated).sum(0)
    total = (w[:, None] * np.where(rated, r, 0.0)).sum(0)
    ok = (weight > 0) & np.isnan(ratings[user])
    scores[ok] = total[ok] / weight[ok]
    if mean_center:
        scores += np.nanmean(ratings[user])
    return scores, kept


class ContinueWatching:
    """Put the next episode of the member's last title first, then use another recommender.

    No learning is involved. Part 1 calls a rule like this an honest baseline to beat, and every
    sequence model should be compared with it before anyone credits it with understanding taste.
    """

    def __init__(self, base):
        self.base = base

    def fit(self, train: Interactions) -> ContinueWatching:
        self.next_episode = train.items.next_episode
        self.base.fit(train)
        return self

    def score_queries(self, q: Queries) -> np.ndarray:
        out = np.array(self.base.score_queries(q), dtype=float)
        last = q.items[:, -1]
        follow = np.where(last >= 0, self.next_episode[last], -1)
        row = np.flatnonzero(follow >= 0)
        out[row, follow[row]] = out.max() + 1
        return out


class ItemKNN:
    """Item-to-item collaborative filtering for implicit events (Linden et al., 2003).

    ``fit`` is the heavy offline step. Scoring only touches the titles a member has played.

    normalize=True divides by the similarity sum, which is right for star ratings and wrong for
    binary events: a weighted average of ones is 1.0 for every title. The option exists so that
    the example can show the failure.
    """

    def __init__(self, n_neighbors: int = 200, shrinkage: float = 10.0, normalize: bool = False):
        self.n_neighbors = n_neighbors
        self.shrinkage = shrinkage
        self.normalize = normalize

    def fit(self, train: Interactions) -> ItemKNN:
        return self.fit_matrix(train.matrix(binary=True))

    def fit_matrix(self, r: csr_matrix) -> ItemKNN:
        self.r = r.tocsr().astype(float)
        norm = np.sqrt(np.asarray(self.r.multiply(self.r).sum(0)).ravel())
        dot = (self.r.T @ self.r).tocoo()
        off = dot.row != dot.col
        row, col, val = dot.row[off], dot.col[off], dot.data[off]
        sim = val / (norm[row] * norm[col])
        if self.shrinkage:
            pattern = (self.r != 0).astype(float)
            support = np.asarray((pattern.T @ pattern).tocsr()[row, col]).ravel()
            sim = sim * support / (support + self.shrinkage)
        # Keep the strongest neighbors of each candidate title.
        order = np.lexsort((-sim, row))
        row, col, sim = row[order], col[order], sim[order]
        rank = np.arange(len(row)) - np.searchsorted(row, row, side="left")
        keep = rank < self.n_neighbors
        n = r.shape[1]
        self.s = csr_matrix((sim[keep], (row[keep], col[keep])), shape=(n, n))
        return self

    def score_queries(self, q: Queries) -> np.ndarray:
        """Online lookup: the similar-items table is from training, the history is fresh."""
        row, col = np.nonzero(q.rows >= 0)
        items = q.data.item[q.rows[row, col]]
        hist = csr_matrix((np.ones(len(row)), (row, items)), shape=(len(q), self.r.shape[1]))
        hist.data[:] = 1.0
        return self.score_history(hist)

    def score_history(self, hist: csr_matrix) -> np.ndarray:
        out = (hist @ self.s.T).toarray()
        if self.normalize:
            weight = ((hist != 0).astype(float) @ self.s.T).toarray()
            out = np.divide(out, weight, out=np.zeros_like(out), where=weight > 0)
        return out
