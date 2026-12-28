"""Splits and features that respect time (Part 2, Section 3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .interactions import Interactions


@dataclass(frozen=True)
class Split:
    """Train on everything before ``cutoff``. The target is what a member newly plays after it."""

    train: Interactions
    test: Interactions
    cutoff: float  # NaN when every member has an own cutoff

    @property
    def end(self) -> float:
        return float(self.test.ts.max())

    def as_of(self, users: np.ndarray) -> np.ndarray:
        """When the list for each member is computed: the cutoff, or the first held-out event."""
        if not np.isnan(self.cutoff):
            return np.full(len(users), self.cutoff)
        first = np.full(self.test.n_users, np.inf)
        np.minimum.at(first, self.test.user, self.test.ts)
        # Just after it, so that training events with the same timestamp stay in the history.
        return np.nextafter(first[users], np.inf)

    def targets(self) -> dict[int, np.ndarray]:
        """Titles that each member played for the first time after the cutoff, in play order."""
        seen = set(zip(self.train.user.tolist(), self.train.item.tolist()))
        out: dict[int, list[int]] = {}
        for u, i in zip(self.test.user.tolist(), self.test.item.tolist()):
            if (u, i) not in seen:
                seen.add((u, i))
                out.setdefault(u, []).append(i)
        return {u: np.array(v) for u, v in out.items()}

    def seen_mask(self) -> np.ndarray:
        m = np.zeros((self.train.n_users, self.train.n_items), bool)
        m[self.train.user, self.train.item] = True
        return m

    def cold_items(self) -> np.ndarray:
        return self.train.popularity() == 0

    def cold_users(self) -> np.ndarray:
        return np.bincount(self.train.user, minlength=self.train.n_users) == 0


def temporal_split(data: Interactions, cutoff: float) -> Split:
    """One cutoff for all members: train on earlier weeks and evaluate on later ones."""
    before = data.ts < cutoff
    if before.all() or not before.any():
        raise ValueError(f"cutoff {cutoff} leaves one side of the split empty")
    return Split(data.subset(before), data.subset(~before), cutoff)


def per_user_split(data: Interactions, test_share: float = 0.2, min_events: int = 5) -> Split:
    """Hold out the last ``test_share`` of each member's own events.

    Order is respected inside a member but not across members: the model may see what others did
    after this member's cutoff. Use it only when one global cutoff leaves too few returning
    members, as in MovieLens-100K, and say so in the report.
    """
    test = np.zeros(len(data), bool)
    for rows in data.histories():
        if len(rows) >= min_events:
            test[rows[-max(1, round(test_share * len(rows))) :]] = True
    return Split(data.subset(~test), data.subset(test), float("nan"))


def point_in_time_mean(
    key: np.ndarray,
    ts: np.ndarray,
    known_at: np.ndarray,
    value: np.ndarray,
    prior: float,
    strength: float = 5.0,
) -> np.ndarray:
    """Average of ``value`` over rows with the same ``key`` that were known before each ``ts``.

    ts:       when the feature is needed, i.e., when the request arrived
    known_at: when ``value`` became known. For "did the member finish" this is the end of the
              play and not its start. A film that is still running has no outcome yet.
    prior:    used with ``strength`` pseudo-rows for short histories. It must itself be known in
              advance (e.g., from an earlier period).
    """
    key, ts, known_at = np.asarray(key), np.asarray(ts, float), np.asarray(known_at, float)
    order = np.lexsort((known_at, key))
    k, t = key[order], known_at[order]
    csum = np.concatenate([[0.0], np.cumsum(np.asarray(value, float)[order])])
    out = np.empty(len(key))
    for one in np.unique(key):
        lo, hi = np.searchsorted(k, one, "left"), np.searchsorted(k, one, "right")
        rows = np.flatnonzero(key == one)
        end = lo + np.searchsorted(t[lo:hi], ts[rows], side="left")
        out[rows] = (csum[end] - csum[lo] + strength * prior) / (end - lo + strength)
    return out
