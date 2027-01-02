"""Does more scale help, and where does it stop? (Part 4, Section 6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class PowerLaw:
    """quality = ceiling - gap * size ** (-slope)."""

    ceiling: float
    gap: float
    slope: float
    rmse: float
    dof: int  # points minus parameters
    identified: bool  # False if the slope ran to its lower bound: no finite ceiling fits

    def predict(self, size) -> np.ndarray:
        return self.ceiling - self.gap * np.asarray(size, float) ** (-self.slope)


def fit_power_law(size, quality, slope_range=(0.01, 3.0)) -> PowerLaw:
    """Least squares for a power law with an intercept.

    For a fixed slope the model is linear in the ceiling and the gap, so only the slope needs a
    search. If quality is still growing steadily with the log of size, no finite ceiling fits,
    the slope runs to its lower bound, and the "ceiling" is as large as the bound is small. Check
    ``identified`` before you read it, and use ``ceiling_interval`` before you quote it.
    """
    size, quality = np.asarray(size, float), np.asarray(quality, float)
    if len(np.unique(size)) < 3:
        raise ValueError("a power law with an intercept needs at least three sizes")
    unit = np.exp(np.log(size).mean())

    def solve(slope):
        a = np.column_stack([np.ones_like(size), -((size / unit) ** (-slope))])
        coef, *_ = np.linalg.lstsq(a, quality, rcond=None)
        return coef, float(((a @ coef - quality) ** 2).sum())

    grid = np.linspace(*slope_range, 200)
    start = grid[np.argmin([solve(s)[1] for s in grid])]
    step = grid[1] - grid[0]
    res = minimize_scalar(
        lambda s: solve(s)[1],
        bounds=(max(slope_range[0], start - step), min(slope_range[1], start + step)),
        method="bounded",
        options={"xatol": 1e-8},
    )
    (ceiling, gap), sse = solve(res.x)
    rmse = (sse / len(size)) ** 0.5
    finite = res.x > slope_range[0] + 1e-3
    return PowerLaw(
        float(ceiling), float(gap * unit**res.x), float(res.x), rmse, len(size) - 3, bool(finite)
    )


def ceiling_interval(
    size, quality, stderr, n_boot: int = 500, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Interval for the ceiling when each quality has a known standard error.

    Returns the lower end, the upper end, and the share of draws with a finite ceiling. A draw
    without one counts as infinity, so the upper end is infinite as soon as more than 2.5% of the
    draws (for level=0.95) have no ceiling. Dropping them would hide the main uncertainty.
    """
    rng = np.random.default_rng(seed)
    draws = np.asarray(quality) + rng.normal(size=(n_boot, len(size))) * np.asarray(stderr)
    fits = [fit_power_law(size, d) for d in draws]
    c = np.sort([f.ceiling if f.identified else np.inf for f in fits])
    lo = c[int((1 - level) / 2 * n_boot)]
    hi = c[min(n_boot - 1, int((1 + level) / 2 * n_boot))]
    return float(lo), float(hi), float(np.isfinite(c).mean())
