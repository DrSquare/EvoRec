"""Would it have happened anyway? (Part 5, Section 5)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def sample_size_two_proportions(
    p_control: float, p_treatment: float, power: float = 0.80, alpha: float = 0.05
) -> int:
    """Members per group for a two-sided z-test. 4.0% versus 4.2% needs about 154,000."""
    if p_control == p_treatment:
        raise ValueError("the two rates must differ")
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    variance = p_control * (1 - p_control) + p_treatment * (1 - p_treatment)
    return int(np.ceil(z**2 * variance / (p_treatment - p_control) ** 2))


@dataclass(frozen=True)
class ABResult:
    difference: float
    ci: tuple[float, float]
    relative: float
    p_value: float


def ab_test(success_c: int, n_c: int, success_t: int, n_t: int, level: float = 0.95) -> ABResult:
    """Difference in proportions. Report the effect and its interval, whatever the p-value says."""
    pc, pt = success_c / n_c, success_t / n_t
    diff = pt - pc
    se = np.sqrt(pc * (1 - pc) / n_c + pt * (1 - pt) / n_t)
    pooled = (success_c + success_t) / (n_c + n_t)
    se0 = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    half = norm.ppf((1 + level) / 2) * se
    return ABResult(
        float(diff),
        (float(diff - half), float(diff + half)),
        float(diff / pc),
        float(2 * norm.sf(abs(diff) / se0)),
    )


@dataclass(frozen=True)
class GapDecomposition:
    """Selection + exposure + targeting = the gap between the two groups that a log compares."""

    selection: float
    exposure: float
    targeting: float

    @property
    def total(self) -> float:
        return self.selection + self.exposure + self.targeting

    def shares(self) -> dict[str, float]:
        return {k: getattr(self, k) / self.total for k in ("selection", "exposure", "targeting")}


def decompose_gap(y0: np.ndarray, y1: np.ndarray, targeted: np.ndarray) -> GapDecomposition:
    """Split E[Y1 | targeted] - E[Y0], as in Zielnicki et al. (2025).

    selection: E[Y0 | targeted] - E[Y0]            they were already more likely to watch
    exposure:  E[Y1 - Y0]                          effect on an average member
    targeting: E[Y1 - Y0 | targeted] - E[Y1 - Y0]  extra effect on the members it was aimed at

    y0 and y1 are viewing probabilities without and with the recommendation. Nobody observes both
    for the same member. They come from a randomized test, or from a choice model as in the paper.
    """
    lift = y1 - y0
    return GapDecomposition(
        float(y0[targeted].mean() - y0.mean()),
        float(lift.mean()),
        float(lift[targeted].mean() - lift.mean()),
    )


@dataclass(frozen=True)
class ShockData:
    """Daily series for pairs of a focal product and a product recommended on its page."""

    focal_visits: np.ndarray  # pairs x days
    rec_clicks: np.ndarray  # clicks from the focal page to the recommended product
    rec_direct: np.ndarray  # direct visits to the recommended product
    causal_share: float  # truth on normal days: clicks that would not have happened anyway


def simulate_shocks(
    n_pairs: int = 400,
    n_days: int = 60,
    causal_rate: float = 0.02,
    convenience_share: float = 0.75,
    correlated_share: float = 0.3,
    seed: int = 0,
) -> ShockData:
    """Click logs with a known answer.

    People who already want both products click the recommendation because it is convenient. On
    one day, the focal product gets a burst of outside traffic (e.g., a TV mention). Those extra
    visitors click only at ``causal_rate``. In ``correlated_share`` of the pairs the burst raises
    demand for both products, which breaks the design unless the pair is filtered out.
    """
    rng = np.random.default_rng(seed)
    base = rng.lognormal(6, 0.5, n_pairs)
    visits = rng.poisson(base[:, None], (n_pairs, n_days)).astype(float)
    # Convenience clicks come from the joint demand of a normal day.
    rate = causal_rate / (1 - convenience_share) * convenience_share
    convenience = rng.poisson(rate * base[:, None], (n_pairs, n_days))
    direct = rng.poisson(0.3 * base[:, None], (n_pairs, n_days)).astype(float)
    day = rng.integers(7, n_days, n_pairs)
    row = np.arange(n_pairs)
    extra = rng.poisson(base * rng.uniform(4, 9, n_pairs))
    correlated = rng.random(n_pairs) < correlated_share
    causal = rng.poisson(causal_rate * visits)
    visits[row, day] += extra
    causal[row, day] += rng.poisson(causal_rate * extra)
    joint = np.where(correlated, rng.poisson(0.10 * extra), 0)
    convenience[row, day] += joint
    direct[row, day] += np.where(correlated, rng.poisson(0.25 * extra), 0)
    clicks = causal + convenience
    normal = np.ones(visits.shape, bool)
    normal[row, day] = False  # the estimator targets the days without a shock
    truth = float(causal[normal].sum() / clicks[normal].sum())
    return ShockData(visits, clicks.astype(float), direct, truth)


@dataclass(frozen=True)
class ShockEstimate:
    causal_share: float
    pairs_used: int


def causal_share_from_shocks(
    data: ShockData, jump: float = 4.0, max_direct_change: float | None = 0.2, window: int = 7
) -> ShockEstimate:
    """Estimate which share of recommendation clicks is caused by the recommendation.

    The idea of Sharma, Hofman, and Watts (2015): on the day when traffic to the focal product
    jumps, see how many extra clicks reach the recommended product. The ratio is the causal
    click-through rate. Keep only pairs whose recommended product saw no jump in direct traffic,
    because otherwise the same event may have raised demand for both. Set ``max_direct_change``
    to None to see what happens without this filter.
    """
    n_pairs, n_days = data.focal_visits.shape
    causal = total = 0.0
    used = 0
    for p in range(n_pairs):
        v, c, d = data.focal_visits[p], data.rec_clicks[p], data.rec_direct[p]
        ratio = np.array([v[t] / v[t - window : t].mean() for t in range(window, n_days)])
        t = int(ratio.argmax()) + window
        if ratio.max() < jump:
            continue
        past = slice(t - window, t)
        if max_direct_change is not None:
            if abs(d[t] / d[past].mean() - 1) > max_direct_change:
                continue
        extra_visits = v[t] - v[past].mean()
        rate = (c[t] - c[past].mean()) / extra_visits
        causal += rate * v[past].sum()
        total += c[past].sum()
        used += 1
    if used == 0:
        raise ValueError("no pair passed the filters")
    return ShockEstimate(float(causal / total), used)


def incremental_clicks(attributed: float, causal_share: float) -> tuple[float, float]:
    """1,000 attributed clicks at a causal share of 25% leave 250 caused and 750 anyway."""
    return attributed * causal_share, attributed * (1 - causal_share)
