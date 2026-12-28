"""The recommendation funnel (Part 1, Section 4) and a tool to find where titles are lost."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .metrics import top_k


def scoring_seconds(n_titles: int, milliseconds_per_title: float) -> float:
    """1,000,000 titles at 0.1 ms each take 100 s. 500 titles take 0.05 s."""
    return n_titles * milliseconds_per_title / 1000


# A source takes a member and returns one cheap score per title.
Source = Callable[[int], np.ndarray]


@dataclass(frozen=True)
class Trace:
    """What survived each stage for one request."""

    eligible: np.ndarray
    retrieved: np.ndarray
    ranked: np.ndarray
    final: np.ndarray


@dataclass
class Funnel:
    """Eligibility, multi-source retrieval, ranking, final selection.

    eligibility: member -> boolean mask over the catalog
    sources:     name -> (cheap scorer, how many titles it may contribute)
    ranker:      (member, candidate titles) -> one score per candidate
    """

    eligibility: Callable[[int], np.ndarray]
    sources: dict[str, tuple[Source, int]]
    ranker: Callable[[int, np.ndarray], np.ndarray]
    item_vectors: np.ndarray
    series: np.ndarray | None = None
    n_rank: int = 100
    n_final: int = 20
    diversity: float = 0.3

    def run(self, user: int) -> Trace:
        ok = self.eligibility(user)
        found: list[int] = []
        for score, quota in self.sources.values():
            s = np.where(ok, score(user), -np.inf)
            best = top_k(s, quota)[0]
            found.extend(best[np.isfinite(s[best])].tolist())
        retrieved = np.array(list(dict.fromkeys(found)), dtype=int)  # merge and drop duplicates
        if retrieved.size == 0:
            empty = np.array([], dtype=int)
            return Trace(np.flatnonzero(ok), empty, empty, empty)
        score = self.ranker(user, retrieved)
        keep = np.argsort(-score, kind="stable")[: self.n_rank]
        ranked = retrieved[keep]
        final = select_diverse(
            ranked,
            score[keep],
            self.item_vectors,
            self.n_final,
            trade_off=1 - self.diversity,
            group=self.series,
        )
        return Trace(np.flatnonzero(ok), retrieved, ranked, final)


def select_diverse(
    candidates: np.ndarray,
    scores: np.ndarray,
    item_vectors: np.ndarray,
    k: int,
    trade_off: float = 0.7,
    group: np.ndarray | None = None,
) -> np.ndarray:
    """Maximal marginal relevance: trade_off * relevance - (1 - trade_off) * max similarity.

    Relevance is min-max scaled within the request. ``group`` (e.g., a series ID, with negative
    values meaning no group) allows at most one title per group.
    """
    candidates, scores = np.asarray(candidates), np.asarray(scores, float)
    span = np.ptp(scores)
    rel = (scores - scores.min()) / span if span > 0 else np.ones_like(scores)
    v = item_vectors[candidates]
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    sim = v @ v.T
    worst = np.zeros(len(candidates))
    free = np.ones(len(candidates), bool)
    out: list[int] = []
    while len(out) < k and free.any():
        value = np.where(free, trade_off * rel - (1 - trade_off) * worst, -np.inf)
        pick = int(value.argmax())
        out.append(pick)
        free[pick] = False
        worst = np.maximum(worst, sim[pick])
        if group is not None and group[candidates[pick]] >= 0:
            free &= group[candidates] != group[candidates[pick]]
    return candidates[out]


STAGES = ("eligibility", "retrieval", "ranking", "final selection", "kept")


def stage_of_loss(trace: Trace, target: int) -> str:
    """The first stage that dropped the title, or "kept"."""
    if target not in trace.eligible:
        return "eligibility"
    if target not in trace.retrieved:
        return "retrieval"
    if target not in trace.ranked:
        return "ranking"
    if target not in trace.final:
        return "final selection"
    return "kept"


def loss_report(traces: Sequence[Trace], targets: Sequence[int]) -> dict[str, float]:
    """Share of sessions lost at each stage: the exercise at the end of Part 5."""
    count = Counter(stage_of_loss(t, y) for t, y in zip(traces, targets, strict=True))
    return {s: count[s] / len(targets) for s in STAGES}
