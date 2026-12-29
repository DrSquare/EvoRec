"""Offline metrics, one group per funnel stage (Part 5, Section 4)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _hits(ranked: Sequence[int], relevant, k: int) -> np.ndarray:
    if k <= 0:
        raise ValueError("k must be positive")
    if len(set(ranked[:k])) != len(ranked[:k]):
        raise ValueError("a ranked list may not contain duplicates")
    rel = set(relevant)
    return np.array([i in rel for i in ranked[:k]], dtype=float)


def precision_at_k(ranked: Sequence[int], relevant, k: int) -> float:
    """Hits in the top k divided by k, also when fewer than k titles were returned."""
    return float(_hits(ranked, relevant, k).sum() / k)


def recall_at_k(ranked: Sequence[int], relevant, k: int) -> float:
    return float(_hits(ranked, relevant, k).sum() / len(set(relevant))) if len(relevant) else np.nan


def reciprocal_rank(ranked: Sequence[int], relevant) -> float:
    hit = np.flatnonzero(_hits(ranked, relevant, max(len(ranked), 1)))
    return float(1 / (hit[0] + 1)) if hit.size else 0.0


def ndcg_at_k(ranked: Sequence[int], relevant, k: int) -> float:
    """NDCG with binary relevance. The ideal list puts min(k, number of relevant) hits first."""
    if not len(relevant):
        return np.nan
    hits = _hits(ranked, relevant, k)
    discount = 1 / np.log2(np.arange(2, k + 2))
    ideal = discount[: min(k, len(set(relevant)))].sum()
    return float((hits * discount[: len(hits)]).sum() / ideal)


def graded_ndcg_at_k(gains: np.ndarray, scores: np.ndarray, k: int) -> float:
    """NDCG for one request group with graded labels, using 2^label - 1 as in LightGBM."""
    gains = 2.0 ** np.asarray(gains, float) - 1
    discount = 1 / np.log2(np.arange(2, k + 2))
    top = gains[np.argsort(-scores, kind="stable")[:k]]
    best = np.sort(gains)[::-1][:k]
    ideal = (best * discount[: len(best)]).sum()
    return float((top * discount[: len(top)]).sum() / ideal) if ideal > 0 else np.nan


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k best scores per row, best first. Ties go to the lower index."""
    scores = np.atleast_2d(scores)
    k = min(k, scores.shape[1])
    # A partition alone would pick arbitrary titles when a tie straddles position k. Use it only
    # to find the k-th best score, then fill the remaining places with the lowest tied indices.
    kth = np.partition(scores, -k, axis=1)[:, [-k]]
    above, tied = scores > kth, scores == kth
    room = k - above.sum(1, keepdims=True)
    chosen = above | (tied & (np.cumsum(tied, axis=1) <= room))
    part = np.nonzero(chosen)[1].reshape(len(scores), k)  # increasing within each row
    order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1, kind="stable")
    return np.take_along_axis(part, order, 1)


def rank_of(scores: np.ndarray, target: np.ndarray) -> np.ndarray:
    """1-based rank of one target per row. Ties count half, so a constant scorer gains nothing."""
    s = scores[np.arange(len(target)), target][:, None]
    return 1 + (scores > s).sum(1) + 0.5 * ((scores == s).sum(1) - 1)


def sampled_rank_of(
    scores: np.ndarray, target: np.ndarray, n_negatives: int, rng: np.random.Generator
) -> np.ndarray:
    """Rank of the target among ``n_negatives`` random other candidates.

    Titles with a score of -inf are hidden (e.g., already watched) and are never drawn.

    Cheap, and inconsistent with the full ranking (Krichene and Rendle, 2020). Provided so that
    the examples can show the problem. Do not use it to choose a model.
    """
    out = np.empty(len(target))
    for r, t in enumerate(target):
        row = scores[r]
        others = np.flatnonzero(np.isfinite(row) & (np.arange(len(row)) != t))
        neg = rng.choice(others, size=min(n_negatives, len(others)), replace=False)
        out[r] = 1 + (row[neg] > row[t]).sum() + 0.5 * (row[neg] == row[t]).sum()
    return out


# ---- The final list: relevance is only one part


def intra_list_diversity(ranked: Sequence[int], item_vectors: np.ndarray) -> float:
    """Average pairwise (1 - cosine). 0 means that every title is a copy of the others."""
    v = item_vectors[np.asarray(ranked)]
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    n = len(v)
    if n < 2:
        return np.nan
    return float(1 - ((v @ v.T).sum() - n) / (n * (n - 1)))


def novelty(ranked: Sequence[int], popularity: np.ndarray) -> float:
    """Average surprise in bits, -log2 of the add-one smoothed share of plays."""
    p = (popularity + 1) / (popularity.sum() + len(popularity))
    return float(-np.log2(p[np.asarray(ranked)]).mean())


def catalog_coverage(lists: np.ndarray, n_items: int) -> float:
    """Share of the catalog shown to at least one member. It does not establish fairness."""
    return len(np.unique(lists)) / n_items


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile interval for a mean. ``values`` must have one entry per member, not per row."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)
