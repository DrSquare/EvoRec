"""The softmax retrieval loss is a multinomial logit model (Part 3, Section 3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp


def logit_probabilities(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """P(i) = exp(s_i / T) / sum_j exp(s_j / T). s / T is the systematic utility."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return np.exp(log_softmax(np.asarray(scores, float) / temperature, axis=-1))


@dataclass(frozen=True)
class LogitFit:
    """Coefficients of a logit model with their standard errors."""

    beta: np.ndarray
    stderr: np.ndarray
    converged: bool


def fit_logit(x: np.ndarray, log_correction: np.ndarray | None = None) -> LogitFit:
    """Maximum likelihood for a conditional logit. The chosen alternative sits in column 0.

    x:              choices x alternatives x attributes
    log_correction: subtracted from the utilities during estimation only. With sampled
                    alternatives this is the log of how many times each one was expected in the
                    sample (McFadden, 1978), which is the same term as logQ in a two-tower loss.
    """
    off = 0.0 if log_correction is None else log_correction

    def nll(beta):
        u = x @ beta - off
        p = np.exp(log_softmax(u, axis=1))
        value = -(u[:, 0] - logsumexp(u, axis=1)).sum()
        mean = np.einsum("na,nak->nk", p, x)
        return value, -(x[:, 0] - mean).sum(0)

    res = minimize(nll, np.zeros(x.shape[2]), jac=True, method="BFGS")
    u = x @ res.x - off
    p = np.exp(log_softmax(u, axis=1))
    mean = np.einsum("na,nak->nk", p, x)
    info = np.einsum("na,nak,nal->kl", p, x, x) - mean.T @ mean
    return LogitFit(res.x, np.sqrt(np.diag(np.linalg.inv(info))), bool(res.success))


def fit_title_appeal(chosen: np.ndarray, recommended: np.ndarray, bonus: bool = True) -> LogitFit:
    """One constant per title, plus a bonus for titles that the service recommended that day.

    The utility of Zielnicki et al. (2025) without its member vectors: appeal of the title + bonus x
    (was it recommended?), and zero for the outside option of watching nothing. Without the bonus,
    the constant of a heavily promoted title absorbs the promotion.

    chosen:      title index per choice, or n_titles for the outside option
    recommended: choices x titles, 1 if the title was recommended for that choice

    Returns n_titles constants, followed by the bonus if it is estimated.
    """
    n, k = recommended.shape
    # Column 0 must hold the choice, so roll each row until its own alternative comes first.
    alternatives = (np.arange(k + 1)[None] + np.asarray(chosen)[:, None]) % (k + 1)
    x = np.eye(k + 1)[alternatives][:, :, :k]
    if bonus:
        shown = np.column_stack([recommended, np.zeros(n)])  # nobody recommends watching nothing
        x = np.concatenate([x, np.take_along_axis(shown, alternatives, 1)[..., None]], -1)
    return fit_logit(x)


def sample_choice_sets(
    chosen: np.ndarray, sampling_prob: np.ndarray, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Chosen title in column 0, then ``n_draws`` draws with replacement from ``sampling_prob``.

    Draws that repeat the chosen title stay in the set. For sampling with replacement, the exact
    correction is log(count / probability), and keeping every copy with -log(probability) adds up
    to the same thing. See Frejinger, Bierlaire, and Ben-Akiva (2009).
    """
    draws = rng.choice(len(sampling_prob), size=(len(chosen), n_draws), p=sampling_prob)
    return np.column_stack([chosen, draws])
