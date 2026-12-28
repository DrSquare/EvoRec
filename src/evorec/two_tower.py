"""Two-tower retrieval with in-batch negatives (Part 3, Sections 2 and 4)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data.interactions import Interactions
from .serving import Queries


def in_batch_loss(
    user: torch.Tensor,
    item: torch.Tensor,
    item_ids: torch.Tensor,
    log_q: torch.Tensor | None,
    temperature: float,
    mask_duplicates: bool = False,
) -> torch.Tensor:
    """Cross-entropy where the other titles in the batch are the ones not chosen.

    log_q: log of each title's sampling probability, one per column. With it, the score estimates
           the probability of a play. Without it, the score estimates lift, i.e., the probability
           divided by the popularity of the title. Training only.
    mask_duplicates: hide the other copies of the positive title. With log_q, leave this off:
           every copy is one draw, and the correction counts every draw (Frejinger et al., 2009).
           Without log_q there is no such accounting, and masking is the usual choice.
    """
    logits = user @ item.T / temperature
    if log_q is not None:
        logits = logits - log_q
    n = len(user)
    if mask_duplicates:
        duplicate = item_ids[None] == item_ids[:, None]
        duplicate.fill_diagonal_(False)
        logits = logits.masked_fill(duplicate, float("-inf"))
    return F.cross_entropy(logits, torch.arange(n, device=user.device))


class StreamingFrequency:
    """Estimate a title's sampling probability from the gap between its appearances.

    Yi et al. (2019), Algorithm 2, with one hash function. Keep the last step at which each
    bucket was seen and a moving average of the gap. The probability is one over the gap. This
    follows a changing catalog without a full count.
    """

    def __init__(self, n_buckets: int, lr: float = 0.05, initial_gap: float = 100.0):
        self.last = np.zeros(n_buckets)
        self.gap = np.full(n_buckets, float(initial_gap))
        self.lr, self.step = lr, 0

    def update(self, item_ids: np.ndarray) -> np.ndarray:
        """Register one batch and return the estimated probability of each of its titles."""
        self.step += 1
        b = np.unique(item_ids % len(self.last))
        self.gap[b] = (1 - self.lr) * self.gap[b] + self.lr * (self.step - self.last[b])
        self.last[b] = self.step
        return self.probability(item_ids)

    def probability(self, item_ids: np.ndarray) -> np.ndarray:
        return 1 / np.maximum(self.gap[item_ids % len(self.gap)], 1.0)


def history_matrix(data: Interactions, length: int) -> np.ndarray:
    """For each event, the member's previous titles, oldest first, padded with -1 on the left.

    Row t never contains the event at t or anything after it.
    """
    out = np.full((len(data), length), -1)
    for rows in data.histories():
        items = data.item[rows]
        for pos, row in enumerate(rows):
            past = items[max(0, pos - length) : pos]
            if past.size:
                out[row, -past.size :] = past
    return out


class TwoTower(nn.Module):
    """The member tower reads recent titles, the title tower reads an ID and metadata.

    features: "id" (collaborative), "content", or "hybrid". The architecture is the same in all
    three cases, which is the point of Part 3, Section 1.
    """

    def __init__(
        self,
        content: np.ndarray,
        dim: int = 64,
        features: str = "hybrid",
        id_dropout: float = 0.1,
        seed: int = 0,
    ):
        super().__init__()
        if features not in ("id", "content", "hybrid"):
            raise ValueError(f"unknown feature set {features!r}")
        torch.manual_seed(seed)
        n_items, n_words = content.shape
        self.features, self.id_dropout = features, id_dropout
        self.register_buffer("content", torch.as_tensor(content))
        self.register_buffer("has_id", torch.ones(n_items))  # 0 for titles without any play
        self.item_id = nn.Embedding(n_items, dim)
        nn.init.normal_(self.item_id.weight, std=0.1)
        self.read = nn.Linear(n_words, dim)
        self.item_out = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.user_out = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.no_history = nn.Parameter(torch.zeros(dim))

    def title_input(self, ids: torch.Tensor) -> torch.Tensor:
        x = 0.0
        if self.features != "content":
            keep = self.has_id[ids]
            if self.training and self.features == "hybrid":
                keep = keep * (torch.rand_like(keep) > self.id_dropout)
            x = x + self.item_id(ids) * keep[..., None]
        if self.features != "id":
            x = x + self.read(self.content[ids])
        return x

    def item_tower(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.title_input(ids)
        return F.normalize(x + self.item_out(x), dim=-1)

    def user_tower(self, history: torch.Tensor) -> torch.Tensor:
        mask = (history >= 0).float()[..., None]
        x = self.title_input(history.clamp(min=0)) * mask
        n = mask.sum(1)
        pooled = torch.where(n > 0, x.sum(1) / n.clamp(min=1), self.no_history)
        return F.normalize(pooled + self.user_out(pooled), dim=-1)


class TwoTowerRecommender:
    """Training loop and serving interface around ``TwoTower``.

    log_q: "count" uses each title's share of the training events, "stream" estimates it on the
           fly with ``StreamingFrequency``, and None turns the correction off.
    """

    def __init__(
        self,
        features: str = "hybrid",
        dim: int = 64,
        temperature: float = 0.1,
        log_q: str | None = "count",
        mask_duplicates: bool | None = None,
        history: int = 20,
        epochs: int = 3,
        batch: int = 512,
        lr: float = 3e-3,
        seed: int = 0,
    ):
        if log_q not in ("count", "stream", None):
            raise ValueError(f"unknown log_q {log_q!r}")
        self.features, self.dim, self.temperature = features, dim, temperature
        self.log_q = log_q
        self.mask_duplicates = log_q is None if mask_duplicates is None else mask_duplicates
        self.history, self.epochs, self.batch, self.lr, self.seed = history, epochs, batch, lr, seed

    def fit(self, train: Interactions) -> TwoTowerRecommender:
        self.model = TwoTower(train.items.content_matrix, self.dim, self.features, seed=self.seed)
        count = train.popularity()
        self.model.has_id.copy_(torch.as_tensor((count > 0).astype(np.float32)))
        by_count = torch.as_tensor(np.log(np.maximum(count, 1) / len(train)), dtype=torch.float32)
        stream = StreamingFrequency(train.n_items)
        hist = torch.as_tensor(history_matrix(train, self.history))
        item = torch.as_tensor(train.item)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(self.seed)
        self.losses: list[float] = []
        self.model.train()
        for _ in range(self.epochs):
            total = 0.0
            for rows in torch.randperm(len(train), generator=gen).split(self.batch):
                ids = item[rows]
                log_q = None
                if self.log_q == "count":
                    log_q = by_count[ids]
                elif self.log_q == "stream":
                    log_q = torch.as_tensor(np.log(stream.update(ids.numpy())), dtype=torch.float32)
                loss = in_batch_loss(
                    self.model.user_tower(hist[rows]),
                    self.model.item_tower(ids),
                    ids,
                    log_q,
                    self.temperature,
                    self.mask_duplicates,
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(rows)
            self.losses.append(total / len(train))
        self.model.eval()
        self.index = self.item_index()  # computed once, then only looked up
        return self

    @torch.no_grad()
    def item_index(self) -> np.ndarray:
        """All title vectors, computed in advance. This is what the ANN index stores."""
        return self.model.item_tower(torch.arange(len(self.model.content))).numpy()

    @torch.no_grad()
    def user_vectors(self, q: Queries) -> np.ndarray:
        """One member vector per request, computed online from the most recent titles."""
        return self.model.user_tower(torch.as_tensor(q.items[:, -self.history :])).numpy()

    def score_queries(self, q: Queries) -> np.ndarray:
        """Plain dot product. The logQ correction belongs to training only."""
        return self.user_vectors(q) @ self.index.T
