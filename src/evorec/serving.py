"""What changes when a list is computed now and shown later (Part 4, Sections 6 and 8)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data.interactions import Interactions
from .metrics import top_k

UNKNOWN_DEVICE = 3


def decay_weight(hours_later, half_life: float) -> np.ndarray:
    """0.5 ** (hours / half-life). With 12 h: 0.89 at 2 h, 0.56 at 10 h, 0.18 at 30 h."""
    return 0.5 ** (np.asarray(hours_later, float) / half_life)


@dataclass(frozen=True)
class Queries:
    """Requests to score. This is the only input that a model gets at serving time.

    as_of:    when the list is computed. An event is known once it has started. Its outcome
              (minutes, finished) is known once it has ended, see ``outcome_known``.
    shown_at: the latest time at which the list may be shown. Titles released up to then are
              candidates, because a service knows its upcoming releases.
    device:   the device of the request, or UNKNOWN_DEVICE for a list computed in advance.
    rows:     the member's known events, oldest first, padded with -1 on the left.
    """

    data: Interactions
    user: np.ndarray
    as_of: np.ndarray
    shown_at: np.ndarray
    device: np.ndarray
    rows: np.ndarray

    def __len__(self) -> int:
        return len(self.user)

    @property
    def items(self) -> np.ndarray:
        return np.where(self.rows >= 0, self.data.item[self.rows], -1)

    @property
    def outcome_known(self) -> np.ndarray:
        return (self.rows >= 0) & (self.data.end[self.rows] <= self.as_of[:, None])

    def take(self, idx: np.ndarray) -> Queries:
        per_row = (self.user, self.as_of, self.shown_at, self.device, self.rows)
        return Queries(self.data, *(x[idx] for x in per_row))


def make_queries(
    data: Interactions,
    user: np.ndarray,
    as_of: np.ndarray | float,
    shown_at: np.ndarray | float | None = None,
    device: np.ndarray | None = None,
    length: int = 200,
) -> Queries:
    """Collect what was known about each member at ``as_of``. ``data`` may contain later events."""
    user = np.asarray(user)
    as_of = np.broadcast_to(np.asarray(as_of, float), user.shape)
    if shown_at is None:
        shown_at = as_of
    shown_at = np.broadcast_to(np.asarray(shown_at, float), user.shape)
    if device is None:
        device = np.full(len(user), UNKNOWN_DEVICE)
    hist = data.histories()
    rows = np.full((len(user), length), -1)
    for q, (u, t) in enumerate(zip(user, as_of)):
        mine = hist[u]
        known = mine[: np.searchsorted(data.ts[mine], t, side="left")][-length:]
        if known.size:
            rows[q, -known.size :] = known
    return Queries(data, user, as_of, shown_at, np.asarray(device), rows)


def hide_unavailable(
    scores: np.ndarray, q: Queries, eligible: np.ndarray | None = None
) -> np.ndarray:
    """Set titles to -inf that the member cannot be shown: not released by ``shown_at``, or not
    eligible (members x titles mask, e.g., licensing or maturity).

    The evaluation calls this for every model. Some models also mask unreleased titles inside
    their own softmax. If the others did not, they would be ranked against a larger catalog.
    """
    ok = q.data.items.release[None] <= q.shown_at[:, None]
    if eligible is not None:
        ok = ok & eligible[q.user]
    return np.where(ok, scores, -np.inf)


def evaluate_at_cache_age(
    model,
    data: Interactions,
    start: float,
    cache_age: float,
    eligible: np.ndarray | None = None,
    k: int = 10,
    trained_until: float | None = None,
) -> dict[str, np.ndarray]:
    """Score every new play after ``start`` with a list that is ``cache_age`` hours old.

    The list hides titles that were already watched when it was computed. It cannot know what was
    watched since, which is exactly the cost of a cache. A play counts as new if the member had
    never played the title before. Plays that the player started by itself are left out, because
    nobody requested a list for them.

    trained_until: when the training data of ``model`` ended. A list that is ``cache_age`` hours old
    at ``start`` was computed at ``start - cache_age``, and a model that has seen later events could
    not have computed it. Shortening the history of the query does not remove those events from
    the weights. Start at least ``cache_age`` hours after the end of training. With this argument,
    an earlier start is an error.

    The reciprocal rank counts ties half. Recall looks at the k titles that ``top_k`` would show.

    Returns one reciprocal rank and one hit per play, the member behind each play so that
    confidence intervals can be clustered, and whether the play was the next episode of the
    member's previous title. Always read results with that split: next episodes are easy, and a
    model can look strong by finding nothing else.
    """
    if trained_until is not None and start - cache_age < trained_until:
        raise ValueError(
            f"a list of age {cache_age} h at hour {start} was computed before the model was trained"
            f" (hour {trained_until}). Start at hour {trained_until + cache_age} or later"
        )
    first = np.zeros(len(data), bool)
    pair = data.user.astype(np.int64) * data.n_items + data.item
    first[np.unique(pair, return_index=True)[1]] = True
    plays = np.flatnonzero(first & (data.ts >= start) & ~data.autoplay)
    device = data.device[plays] if cache_age == 0 else None  # a cached list cannot know it
    q = make_queries(data, data.user[plays], data.ts[plays] - cache_age, data.ts[plays], device)
    before = make_queries(data, data.user[plays], data.ts[plays], length=1).items[:, 0]
    follows = np.where(before >= 0, data.items.next_episode[before], -1) == data.item[plays]
    seen_rows = data.histories()
    rr, hit = np.empty(len(plays)), np.empty(len(plays))
    for part in np.array_split(np.arange(len(plays)), len(plays) // 512 + 1):
        s = np.asarray(model.score_queries(q.take(part)), dtype=float)
        s = hide_unavailable(s, q.take(part), eligible)
        for r, j in enumerate(part):
            mine = seen_rows[q.user[j]]
            s[r, data.item[mine[data.ts[mine] < q.as_of[j]]]] = -np.inf
        target = data.item[plays[part]]
        shown = (top_k(s, k) == target[:, None]).any(1)
        st = s[np.arange(len(part)), target][:, None]
        rank = 1 + (s > st).sum(1) + 0.5 * ((s == st).sum(1) - 1)
        found = np.isfinite(st[:, 0])  # a hidden target is a miss, not a tie among hidden titles
        rr[part], hit[part] = np.where(found, 1 / rank, 0.0), found & shown
    return {
        "mrr": rr,
        f"recall@{k}": hit,
        "user": data.user[plays],
        "play": plays,
        "next_episode": follows,
    }


def cluster_mean_ci(values: np.ndarray, cluster: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """Mean over plays with a 95% bootstrap interval that resamples members, not plays.

    Pass the difference of two models on the same plays to get a paired comparison, which is much
    sharper than checking whether two intervals overlap.
    """
    ids, inv = np.unique(cluster, return_inverse=True)
    total, count = np.bincount(inv, values), np.bincount(inv)
    draw = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    boot = total[draw].sum(1) / count[draw].sum(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def procrustes_align(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """Orthogonal map R that minimizes ||new @ R - old||. Fit it on titles present in both.

    Two trainings of the same model give two spaces that differ by an arbitrary rotation. An
    orthogonal map leaves every dot product inside the new space unchanged, so ranking quality is
    not touched while downstream teams keep a stable space.
    """
    u, _, vt = np.linalg.svd(new.T @ old, full_matrices=False)
    return u @ vt
