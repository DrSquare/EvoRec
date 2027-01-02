"""Two-tower retrieval with in-batch negatives (Part 3, Sections 2, 4, and 6)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data.interactions import Interactions
from .serving import Queries

COPIES = ("keep", "once", "mask")


def in_batch_loss(
    user: torch.Tensor,
    item: torch.Tensor,
    item_ids: torch.Tensor,
    log_q: torch.Tensor | None,
    temperature: float,
    copies: str = "keep",
    available: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy where the other titles in the batch are the ones not chosen.

    user:     one row per play.
    item:     one row per column of the batch. The first ``len(user)`` rows are the played titles,
              in the same order as ``user``. Further rows are extra negatives.
    item_ids: the title behind each row of ``item``.
    log_q:    log of each title's sampling probability, one per row of ``item``. With it, the score
              estimates the probability of a play. Without it, the score estimates lift, i.e., the
              probability divided by the popularity of the title. Training only.
    copies:   what to do with a title that fills several columns. It has to match ``log_q``.
              "keep" keeps every column. Right when q is the title's share of plays: every copy is
              one draw, and the correction counts every draw (Frejinger et al., 2009).
              "once" keeps one column per title. Right when q is the probability that the title
              appears in the batch at all, as in ``StreamingFrequency``.
              "mask" hides the other copies of the positive title only. This is the usual choice
              without ``log_q``, where nothing accounts for the copies.
    available: optional plays x columns mask. False hides a title that the member could not have
              played at that time, e.g., because it was not released yet.
    """
    if copies not in COPIES:
        raise ValueError(f"copies must be one of {COPIES}, got {copies!r}")
    label = torch.arange(len(user), device=user.device)
    if copies == "once":
        _, column = torch.unique(item_ids, return_inverse=True)
        first = torch.full((int(column.max()) + 1,), len(item_ids), device=user.device)
        first.scatter_reduce_(0, column, torch.arange(len(item_ids), device=user.device), "amin")
        item, label = item[first], column[: len(user)]
        log_q = None if log_q is None else log_q[first]
        available = None if available is None else available[:, first]
    logits = user @ item.T / temperature
    if log_q is not None:
        logits = logits - log_q
    if copies == "mask":
        duplicate = item_ids[None] == item_ids[: len(user), None]
        duplicate[label, label] = False
        logits = logits.masked_fill(duplicate, float("-inf"))
    if available is not None:
        logits = logits.masked_fill(~available, float("-inf"))
    return F.cross_entropy(logits, label)


class StreamingFrequency:
    """Estimate a title's sampling probability from the gap between its appearances.

    Yi et al. (2019), Algorithm 2, with one hash function. Keep the last step at which each
    bucket was seen and a moving average of the gap. The probability is one over the gap. This
    follows a changing catalog without a full count.

    Please note what is estimated: the probability that a title appears in a batch at all. A hit
    that fills five columns of every batch gets 1.0 and not 5 / batch. The loss therefore needs one
    column per title (``copies="once"``).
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

    The ID of a title without any play is untrained. Part 3, Section 6 maps such IDs to shared
    buckets. Here they all share one bucket, whose vector is fixed at zero. ``id_dropout`` sends 10%
    of the known IDs there during training, so the title tower learns to work from metadata alone.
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

    log_q:   "count" uses each title's share of the training plays, "stream" estimates how often a
             title appears in a batch with ``StreamingFrequency``, and None turns it off.
    copies:  see ``in_batch_loss``. The default follows from ``log_q``: "keep" for "count", "once"
             for "stream", and "mask" for None.
    uniform: number of titles drawn uniformly from the catalog and added to every batch as extra
             negatives (mixed negative sampling, Yang et al., 2020). In-batch negatives never
             contain a title without plays, so nothing has ever pushed its score down. A drawn title
             counts only for plays after its release. Otherwise the model learns that every new
             title is a bad one. Needs ``log_q="count"``.
    """

    def __init__(
        self,
        features: str = "hybrid",
        dim: int = 64,
        temperature: float = 0.1,
        log_q: str | None = "count",
        copies: str | None = None,
        uniform: int = 0,
        history: int = 20,
        epochs: int = 3,
        batch: int = 512,
        lr: float = 3e-3,
        seed: int = 0,
    ):
        if log_q not in ("count", "stream", None):
            raise ValueError(f"unknown log_q {log_q!r}")
        if uniform and log_q != "count":
            raise ValueError("uniform negatives need log_q='count', since q mixes two rules")
        self.features, self.dim, self.temperature = features, dim, temperature
        self.log_q, self.uniform = log_q, uniform
        self.copies = copies or {"count": "keep", "stream": "once", None: "mask"}[log_q]
        self.history, self.epochs, self.batch, self.lr, self.seed = history, epochs, batch, lr, seed

    def fit(self, train: Interactions) -> TwoTowerRecommender:
        self.model = TwoTower(train.items.content_matrix, self.dim, self.features, seed=self.seed)
        count = train.popularity()
        self.model.has_id.copy_(torch.as_tensor((count > 0).astype(np.float32)))
        share = torch.as_tensor(np.maximum(count, 1) / len(train))
        stream = StreamingFrequency(train.n_items)
        hist = torch.as_tensor(history_matrix(train, self.history))
        item = torch.as_tensor(train.item)
        ts, release = torch.as_tensor(train.ts), torch.as_tensor(train.items.release)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(self.seed)
        self.losses: list[float] = []
        self.model.train()
        for _ in range(self.epochs):
            total = 0.0
            for rows in torch.randperm(len(train), generator=gen).split(self.batch):
                ids, available = item[rows], None
                if self.uniform:
                    extra = torch.randint(train.n_items, (self.uniform,), generator=gen)
                    ids = torch.cat([ids, extra])
                    available = release[ids][None] <= ts[rows][:, None]
                    available[:, : len(rows)] = True  # in-batch columns stay as they are
                log_q = None
                if self.log_q == "count":
                    q = share[ids]
                    if self.uniform:  # each column is a play or a uniform draw
                        n, m = len(rows), self.uniform
                        q = (n * q + m / train.n_items) / (n + m)
                    log_q = q.log().float()
                elif self.log_q == "stream":
                    log_q = torch.as_tensor(np.log(stream.update(ids.numpy())), dtype=torch.float32)
                loss = in_batch_loss(
                    self.model.user_tower(hist[rows]),
                    self.model.item_tower(ids),
                    ids,
                    log_q,
                    self.temperature,
                    self.copies,
                    available,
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
