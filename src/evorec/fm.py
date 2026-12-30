"""Factorization machine (Part 2, Section 6; Rendle, 2010)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def pairwise_naive(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Sum over feature pairs of <v_i, v_j> x_i x_j, written as defined. O(k n^2)."""
    n = x.shape[-1]
    total = x.new_zeros(x.shape[:-1])
    for i in range(n):
        for j in range(i + 1, n):
            total = total + (v[i] @ v[j]) * x[..., i] * x[..., j]
    return total


def pairwise_linear(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The same number in O(k n): half of (square of the sum minus sum of the squares)."""
    vx = x @ v
    return 0.5 * ((vx**2) - (x**2) @ (v**2)).sum(-1)


class FactorizationMachine(nn.Module):
    """y = w0 + sum_i w_i x_i + sum_{i<j} <v_i, v_j> x_i x_j for categorical fields.

    Input is a batch of active feature indices, one per field. With two fields, member ID and
    title ID, this is matrix factorization with biases.
    """

    def __init__(self, n_features: int, n_factors: int = 8, init_scale: float = 0.05):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.linear = nn.Embedding(n_features, 1)
        self.factors = nn.Embedding(n_features, n_factors)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.factors.weight, std=init_scale)

    def forward(self, active: torch.Tensor) -> torch.Tensor:
        v = self.factors(active)
        pair = 0.5 * (v.sum(1) ** 2 - (v**2).sum(1)).sum(-1)
        return self.bias + self.linear(active).sum((1, 2)) + pair


def fit_fm(
    active: torch.Tensor,
    y: torch.Tensor,
    n_features: int,
    n_factors: int = 8,
    epochs: int = 300,
    lr: float = 0.03,
    l2: float = 1e-3,
    seed: int = 0,
) -> FactorizationMachine:
    """Full-batch squared-error fit with Adam. Enough for the teaching examples."""
    torch.manual_seed(seed)
    fm = FactorizationMachine(n_features, n_factors)
    opt = torch.optim.Adam(fm.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        penalty = l2 * (fm.linear.weight.pow(2).sum() + fm.factors.weight.pow(2).sum())
        loss = (fm(active) - y).pow(2).mean() + penalty / len(y) ** 0.5
        loss.backward()
        opt.step()
    return fm


def fit_pair_dummies(active: np.ndarray, y: np.ndarray, n_features: int, l2: float = 1.0):
    """Ridge regression with main effects and one dummy per pair of active features.

    This is the "regression with explicit interaction terms" of Part 2, Section 6. A pair that
    never occurs in training keeps a coefficient of zero, so its prediction is the main effects
    alone. Returns a function that predicts from rows of active feature indices; its ``beta``
    and ``design`` attributes expose the coefficients and the design matrix.
    """
    active = np.asarray(active)
    n_fields = active.shape[1]
    pairs = [(a, b) for a in range(n_fields) for b in range(a + 1, n_fields)]

    def design(rows: np.ndarray) -> np.ndarray:
        rows = np.atleast_2d(rows)
        x = np.zeros((len(rows), 1 + n_features + len(pairs) * n_features**2))
        x[:, 0] = 1
        r = np.arange(len(rows))
        for f in range(n_fields):
            x[r, 1 + rows[:, f]] = 1
        for k, (a, b) in enumerate(pairs):
            x[r, 1 + n_features + k * n_features**2 + rows[:, a] * n_features + rows[:, b]] = 1
        return x

    x = design(active)
    penalty = l2 * np.eye(x.shape[1])
    penalty[0, 0] = 0
    beta = np.linalg.solve(x.T @ x + penalty, x.T @ np.asarray(y, float))

    def predict(rows) -> np.ndarray:
        return design(np.asarray(rows)) @ beta

    predict.beta, predict.design = beta, design
    return predict
