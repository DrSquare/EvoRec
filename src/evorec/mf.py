"""Matrix factorization for ratings and for implicit events (Part 2, Section 6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data.interactions import Interactions
from .serving import Queries


def fit_biases(ratings: np.ndarray, l2: float = 1.0, n_iter: int = 500):
    """Global mean plus ridge-penalized member and title biases, on observed cells only."""
    seen = ~np.isnan(ratings)
    mu = ratings[seen].mean()
    x = np.where(seen, ratings - mu, 0.0)
    bu, bi = np.zeros(ratings.shape[0]), np.zeros(ratings.shape[1])
    for _ in range(n_iter):
        bu = (x - seen * bi[None]).sum(1) / (seen.sum(1) + l2)
        bi = (x - seen * bu[:, None]).sum(0) / (seen.sum(0) + l2)
    return float(mu), bu, bi


@dataclass
class RatingMF:
    """rating = mean + member bias + title bias + p . q (Koren, Bell, and Volinsky, 2009).

    The biases are fitted first and then held fixed, as in the article. Fitting everything
    jointly is also common and gives slightly different numbers.
    """

    mu: float
    user_bias: np.ndarray
    item_bias: np.ndarray
    p: np.ndarray
    q: np.ndarray
    loss: float  # squared error plus the penalty on p and q

    def predict(self) -> np.ndarray:
        return self.mu + self.user_bias[:, None] + self.item_bias[None] + self.p @ self.q.T


def fit_rating_mf(
    ratings: np.ndarray,
    n_factors: int = 1,
    l2_bias: float = 1.0,
    l2_factor: float = 0.3,
    n_iter: int = 400,
    seed: int = 0,
    init_scale: float = 0.5,
) -> RatingMF:
    """Alternating least squares from one random start."""
    mu, bu, bi = fit_biases(ratings, l2_bias)
    seen = (~np.isnan(ratings)).astype(float)
    x = np.where(seen > 0, ratings - mu - bu[:, None] - bi[None], 0.0)
    rng = np.random.default_rng(seed)
    p = rng.normal(0, init_scale, (ratings.shape[0], n_factors))
    q = rng.normal(0, init_scale, (ratings.shape[1], n_factors))
    eye = l2_factor * np.eye(n_factors)

    def solve(y, w, f):  # one ridge regression per row of y
        gram = np.einsum("rc,ck,cl->rkl", w, f, f) + eye
        return np.linalg.solve(gram, (y @ f)[..., None])[..., 0]

    for _ in range(n_iter):
        p = solve(x, seen, q)
        q = solve(x.T, seen.T, p)
    err = seen * (x - p @ q.T)
    loss = float((err**2).sum() + l2_factor * ((p**2).sum() + (q**2).sum()))
    return RatingMF(mu, bu, bi, p, q, loss)


def restarts(ratings: np.ndarray, seeds, **kwargs) -> list[RatingMF]:
    """The objective is not convex in p and q together. Fit from several starts, best first."""
    return sorted((fit_rating_mf(ratings, seed=s, **kwargs) for s in seeds), key=lambda m: m.loss)


class ImplicitALS:
    """Confidence-weighted matrix factorization for plays (Hu, Koren, and Volinsky, 2008).

    Every blank enters as a zero with confidence 1, and a play enters as a one with confidence
    1 + alpha. This is how "blank" can be used without calling it a dislike at full weight.
    """

    def __init__(
        self, n_factors: int = 16, alpha: float = 2.0, l2: float = 20.0, n_iter: int = 12, seed=0
    ):
        self.n_factors, self.alpha, self.l2, self.n_iter, self.seed = (
            n_factors,
            alpha,
            l2,
            n_iter,
            seed,
        )

    def _solve(self, r, f):
        base = f.T @ f + self.l2 * np.eye(self.n_factors)
        out = np.zeros((r.shape[0], self.n_factors))
        for row in range(r.shape[0]):
            idx = r.indices[r.indptr[row] : r.indptr[row + 1]]
            if idx.size:
                g = f[idx]
                out[row] = np.linalg.solve(base + self.alpha * g.T @ g, (1 + self.alpha) * g.sum(0))
        return out

    def fit(self, train: Interactions) -> ImplicitALS:
        r = train.matrix(binary=True)
        rt = r.T.tocsr()
        rng = np.random.default_rng(self.seed)
        self.q = rng.normal(0, 0.1, (train.n_items, self.n_factors))
        for _ in range(self.n_iter):
            self.p = self._solve(r, self.q)
            self.q = self._solve(rt, self.p)
        return self

    def score_queries(self, q: Queries) -> np.ndarray:
        """The member vector is from training time. Newer events need a new fit or a fold-in."""
        return self.p[q.user] @ self.q.T


class BPRMF:
    """Bayesian Personalized Ranking (Rendle et al., 2009): learn from pairs.

    The only assumption is that a played title is preferred to an unplayed one. The negative
    sampling rule is explicit: uniform over the catalog, rejecting titles the member has played.
    """

    def __init__(
        self,
        n_factors: int = 16,
        lr: float = 0.05,
        l2: float = 0.03,
        n_epochs: int = 60,
        batch: int = 512,
        seed: int = 0,
    ):
        self.n_factors, self.lr, self.l2 = n_factors, lr, l2
        self.n_epochs, self.batch, self.seed = n_epochs, batch, seed

    def fit(self, train: Interactions) -> BPRMF:
        rng = np.random.default_rng(self.seed)
        r = train.matrix(binary=True).tocoo()
        played = np.zeros((train.n_users, train.n_items), bool)
        played[r.row, r.col] = True
        self.p = rng.normal(0, 0.1, (train.n_users, self.n_factors))
        self.q = rng.normal(0, 0.1, (train.n_items, self.n_factors))
        self.b = np.zeros(train.n_items)
        for _ in range(self.n_epochs):
            for rows in np.array_split(rng.permutation(r.nnz), max(1, r.nnz // self.batch)):
                u, i = r.row[rows], r.col[rows]
                j = rng.integers(0, train.n_items, len(rows))
                for _ in range(20):
                    bad = played[u, j]
                    if not bad.any():
                        break
                    j[bad] = rng.integers(0, train.n_items, bad.sum())
                self._step(u, i, j)
        return self

    def _step(self, u, i, j):
        pu, qi, qj = self.p[u], self.q[i], self.q[j]
        x = ((qi - qj) * pu).sum(1) + self.b[i] - self.b[j]
        g = 1 / (1 + np.exp(np.clip(x, -30, 30)))  # gradient of log sigmoid(x)
        lr, l2 = self.lr, self.l2
        np.add.at(self.p, u, lr * (g[:, None] * (qi - qj) - l2 * pu))
        np.add.at(self.q, i, lr * (g[:, None] * pu - l2 * qi))
        np.add.at(self.q, j, lr * (-g[:, None] * pu - l2 * qj))
        np.add.at(self.b, i, lr * (g - l2 * self.b[i]))
        np.add.at(self.b, j, lr * (-g - l2 * self.b[j]))

    def score_queries(self, q: Queries) -> np.ndarray:
        return self.p[q.user] @ self.q.T + self.b
