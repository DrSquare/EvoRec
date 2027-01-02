"""Cold start is two problems (Part 3, Section 6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data.interactions import Interactions


class PopularInContext:
    """Fallback for a member without history: what is popular in the same context.

    The context here is the device. Counts are smoothed toward the overall popularity, so a
    small context does not produce a noisy list.
    """

    def __init__(self, window_days: float = 14, strength: float = 200.0):
        self.window_days, self.strength = window_days, strength

    def fit(self, train: Interactions) -> PopularInContext:
        recent = train.ts >= train.ts.max() - 24 * self.window_days
        overall = np.bincount(train.item[recent], minlength=train.n_items) + 1e-9
        prior = overall / overall.sum()
        self.share = np.stack(
            [
                (np.bincount(train.item[recent & (train.device == d)], minlength=train.n_items)
                 + self.strength * prior)
                / ((recent & (train.device == d)).sum() + self.strength)
                for d in range(train.device.max() + 1)
            ]
        )  # fmt: skip
        return self

    def scores_for(self, device: np.ndarray) -> np.ndarray:
        return self.share[device]


@dataclass(frozen=True)
class BanditResult:
    plays: float  # total plays over the horizon, averaged over runs
    regret: float  # plays lost against always showing the best title
    found_best: float  # share of runs in which the best title got the most impressions


def run_bandit(
    policy: str,
    appeal: np.ndarray,
    prior_plays: np.ndarray,
    prior_shows: np.ndarray,
    horizon: int = 5000,
    runs: int = 200,
    epsilon: float = 0.1,
    seed: int = 0,
) -> BanditResult:
    """One slot, many titles, unknown appeal.

    New titles enter with little or no evidence. "greedy" always shows the best estimate so far,
    "epsilon" adds random shows, and "thompson" samples from the Beta posterior, so that a title
    is tried in proportion to the chance that it is the best one.
    """
    rng = np.random.default_rng(seed)
    n = len(appeal)
    a = np.tile(prior_plays + 1.0, (runs, 1))
    b = np.tile(prior_shows - prior_plays + 1.0, (runs, 1))
    shows = np.zeros((runs, n))
    plays = np.zeros(runs)
    row = np.arange(runs)
    for _ in range(horizon):
        if policy == "thompson":
            pick = rng.beta(a, b).argmax(1)
        elif policy in ("greedy", "epsilon"):
            pick = (a / (a + b)).argmax(1)
            if policy == "epsilon":
                explore = rng.random(runs) < epsilon
                pick = np.where(explore, rng.integers(0, n, runs), pick)
        else:
            raise ValueError(f"unknown policy {policy!r}")
        win = rng.random(runs) < appeal[pick]
        a[row, pick] += win
        b[row, pick] += ~win
        shows[row, pick] += 1
        plays += win
    best = int(np.argmax(appeal))
    expected = (shows * appeal).sum(1)
    return BanditResult(
        plays=float(plays.mean()),
        regret=float((horizon * appeal[best] - expected).mean()),
        found_best=float((shows.argmax(1) == best).mean()),
    )


def blended_lift(shares: np.ndarray, lifts: np.ndarray) -> float:
    """Overall relative change when segments of equal baseline move by different amounts.

    With 5% of requests 10% worse and 95% of requests 1% better, the average still rises by
    0.45%, and the average is what a dashboard shows.
    """
    shares = np.asarray(shares, float)
    if not np.isclose(shares.sum(), 1):
        raise ValueError("shares must sum to one")
    return float(shares @ np.asarray(lifts, float))
