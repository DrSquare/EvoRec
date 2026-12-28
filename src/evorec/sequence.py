"""A small foundation-style model on event tokens (Part 4, Sections 2 to 6).

P(next title | earlier events and their outcomes, current request)

It is SASRec (Kang and McAuley, 2018) plus the design choices that Netflix describes:
request-time and post-action features, event weights, multi-token targets, an auxiliary genre
head, metadata-aware title embeddings mixed by age, and an optional low-rank output projection.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data.interactions import Interactions
from .serving import UNKNOWN_DEVICE, Queries


@dataclass(frozen=True)
class EventModelConfig:
    dim: int = 64
    layers: int = 2
    heads: int = 2
    dropout: float = 0.2
    window: int = 50  # tokens the model can read
    out_dim: int | None = None  # project the final vector before the softmax
    half_life: float | None = None  # hours; None trains on the single next title
    horizon: float = 96.0  # hours; later titles are not targets
    weight_events: bool = True  # a 5-minute clip counts for less than a 2-hour film
    genre_weight: float = 0.1  # auxiliary target, 0 turns it off
    features: str = "hybrid"  # "id" or "hybrid"
    id_dropout: float = 0.1
    use_outcomes: bool = True  # post-action features of earlier steps
    use_request: bool = True  # request-time features of the current step
    single_target: int | None = None  # ablation: examples per member with one target each
    shuffle_history: bool = False  # ablation: permute the past, needs single_target
    epochs: int = 20
    batch: int = 64
    lr: float = 2e-3
    weight_decay: float = 0.01
    seed: int = 0


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).unbind(2)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.n2(x))


def warmup_and_decay(opt: torch.optim.Optimizer, lr: float, steps: int):
    """One-cycle schedule. PyTorch needs at least a few steps for the warm-up phase."""
    return torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=max(steps, 20), pct_start=0.1)


@dataclass
class Batch:
    """Position j reads events before j and the request of event j, and predicts event j."""

    item: torch.Tensor  # previous title, or n_items for the start token
    outcome: torch.Tensor  # previous outcome: log minutes, finished
    device: torch.Tensor  # current request
    context: torch.Tensor  # current request: weekend, log hours since the last event
    ts: torch.Tensor  # current request time
    target: torch.Tensor  # title of event j, or -1 for padding
    value: torch.Tensor  # training weight of event j


class EventTransformer(nn.Module):
    def __init__(self, cfg: EventModelConfig, items, n_genres: int, trained: np.ndarray):
        super().__init__()
        self.cfg = cfg
        n_items, d = len(items), cfg.dim
        self.n_items = n_items
        content = items.content_matrix
        self.register_buffer("content", torch.as_tensor(content))
        self.register_buffer("release", torch.as_tensor(items.release, dtype=torch.float32))
        self.register_buffer("has_id", torch.as_tensor(trained.astype(np.float32)))
        self.id = nn.Embedding(n_items + 1, d)  # the last row is the start token
        nn.init.normal_(self.id.weight, std=0.02)
        self.read = nn.Linear(content.shape[1], d, bias=False)
        self.gate = nn.Parameter(torch.tensor([-1.0, 1.0]))  # intercept and slope in log(age)
        self.id_bias = nn.Parameter(torch.zeros(n_items))
        self.read_bias = nn.Linear(content.shape[1], 1, bias=False)
        self.position = nn.Embedding(cfg.window + 1, d)
        nn.init.normal_(self.position.weight, std=0.02)
        self.outcome = nn.Linear(2, d)
        self.device = nn.Embedding(4, d)
        nn.init.normal_(self.device.weight, std=0.02)
        self.context = nn.Linear(2, d)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(d, cfg.heads, cfg.dropout) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        out = cfg.out_dim or d
        self.shrink = nn.Linear(d, out, bias=False) if cfg.out_dim else nn.Identity()
        self.shrink_item = nn.Linear(d, out, bias=False) if cfg.out_dim else nn.Identity()
        self.genre = nn.Linear(d, n_genres)

    def id_share(self, ts: torch.Tensor) -> torch.Tensor:
        """How much each title leans on its ID embedding at each time: requests x titles.

        A title starts on its metadata and moves to its ID as it ages. Titles released before the
        log began count as one year old. A title without a training event has no usable ID.
        """
        if self.cfg.features == "id":
            return torch.ones(len(ts), self.n_items)
        age = (ts[:, None] - self.release[None]).clamp(min=0) / 24
        age = torch.where(self.release[None] <= 0, age + 365.0, age)
        share = torch.sigmoid(self.gate[0] + F.softplus(self.gate[1]) * torch.log1p(age))
        share = share * self.has_id[None]
        if self.training and self.cfg.id_dropout:
            share = share * (torch.rand(self.n_items) > self.cfg.id_dropout)[None]
        return share

    def hidden(self, b: Batch) -> torch.Tensor:
        n, t = b.item.shape
        start = b.item == self.n_items
        ids = b.item.clamp(max=self.n_items - 1)
        x_id = self.id(b.item)
        if self.cfg.features == "hybrid":
            # The input side uses the age at the current request, which is within the window.
            age = (b.ts - self.release[ids]).clamp(min=0) / 24
            age = torch.where(self.release[ids] <= 0, age + 365.0, age)
            g = torch.sigmoid(self.gate[0] + F.softplus(self.gate[1]) * torch.log1p(age))
            g = g * self.has_id[ids]
            if self.training and self.cfg.id_dropout:
                g = g * (torch.rand_like(g) > self.cfg.id_dropout)
            mixed = g[..., None] * x_id + (1 - g[..., None]) * self.read(self.content[ids])
            x_id = torch.where(start[..., None], x_id, mixed)
        x = x_id * self.cfg.dim**0.5 + self.position(torch.arange(t))[None]
        if self.cfg.use_outcomes:
            x = x + self.outcome(b.outcome)
        if self.cfg.use_request:
            x = x + self.device(b.device) + self.context(b.context)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def catalog_logits(self, h, ts, shown_at=None) -> torch.Tensor:
        """One logit per request and title. Titles that are not released yet are not a choice."""
        shown_at = ts if shown_at is None else shown_at
        h = self.shrink(h)
        by_id = h @ self.shrink_item(self.id.weight[:-1]).T + self.id_bias
        if self.cfg.features == "hybrid":
            meta = self.shrink_item(self.read(self.content))
            by_meta = h @ meta.T + self.read_bias(self.content).squeeze(-1)
            g = self.id_share(ts)
            logits = g * by_id + (1 - g) * by_meta
        else:
            logits = by_id
        return logits.masked_fill(self.release[None] > shown_at[:, None], float("-inf"))


def multi_token_weights(ts: torch.Tensor, half_life: float | None, horizon: float) -> torch.Tensor:
    """Weight of the title at step k when predicting from step j: batch x j x k.

    half_life=None keeps only k = j, the single next title.
    """
    t = ts.shape[1]
    if half_life is None:
        return torch.eye(t).expand(len(ts), t, t)
    later = ts[:, None, :] - ts[:, :, None]
    ahead = torch.triu(torch.ones(t, t))
    return torch.where((later <= horizon), 0.5 ** (later.clamp(min=0) / half_life), 0.0) * ahead


class EventModel:
    """Training and serving around ``EventTransformer``."""

    def __init__(self, config: EventModelConfig | None = None, **overrides):
        self.cfg = replace(config or EventModelConfig(), **overrides)

    # ---- batches

    def _inputs(self, data, prev, ts, device, request) -> dict[str, torch.Tensor]:
        """Input tensors for training and for serving, so that the two cannot drift apart.

        prev:    row of the event that each position reads, or -1
        ts:      time at which each position makes its prediction
        request: positions whose request features may be used

        The outcome of an event that is still running at ``ts`` is not known yet, and stays zero.
        """
        read = prev >= 0
        done = read & (data.end[prev] <= ts)
        minutes = np.where(done, np.log1p(data.value[prev]) / 5, 0)
        outcome = np.stack([minutes, np.where(done, data.finished[prev], 0)], -1)
        gap = np.where(read, ts - data.end[prev], 0.0).clip(0)
        context = np.stack([(ts // 24) % 7 >= 5, np.log1p(gap) / 5], -1) * request[..., None]
        return dict(
            item=torch.as_tensor(np.where(read, data.item[prev], data.n_items)),
            outcome=torch.as_tensor(outcome.astype(np.float32)),
            device=torch.as_tensor(np.where(request, device, UNKNOWN_DEVICE)),
            context=torch.as_tensor(context.astype(np.float32)),
            ts=torch.as_tensor(ts, dtype=torch.float32),
        )

    def _train_batch(self, data: Interactions, hist, users, rng) -> Batch:
        """One window per member. Every position is a target, and it reads only earlier events."""
        w = self.cfg.window
        windows = []
        for u in users:
            mine = hist[u]
            if len(mine) > w:  # overlapping windows, so that long histories are fully used
                s = rng.integers(0, len(mine) - w + 1)
                mine = mine[s : s + w]
            windows.append(mine)
        rows = np.full((len(users), max(map(len, windows))), -1)
        for r, mine in enumerate(windows):
            rows[r, : len(mine)] = mine
        real = rows >= 0
        prev = np.concatenate([np.full((len(users), 1), -1), rows[:, :-1]], 1)
        # The request is unknown when a list is computed in advance, so train for that case too.
        blind = rng.random(rows.shape) < 0.3
        device = np.where(blind, UNKNOWN_DEVICE, data.device[rows])
        inputs = self._inputs(data, prev, np.where(real, data.ts[rows], 0.0), device, real)
        return Batch(**inputs, **self._targets(data, rows))

    def _single_batch(self, data: Interactions, hist, events, place, rng) -> Batch:
        """One target per row: event ``place`` of its member, given the events before it.

        This is slower than ``_train_batch`` and is used for the order ablation. Permuting a whole
        window would put later events, and often the label itself, among the inputs of earlier
        positions. Here only the past of the single target is permuted.
        """
        pasts, lasts = [], []
        for e in events:
            mine = hist[data.user[e]]
            past = mine[max(0, place[e] - self.cfg.window + 1) : place[e]]
            lasts.append(past[-1] if len(past) else -1)
            pasts.append(rng.permutation(past) if self.cfg.shuffle_history else past)
        prev, n = self._pack(pasts)
        blind = rng.random(len(events)) < 0.3
        device = np.where(blind, UNKNOWN_DEVICE, data.device[events])
        rows = np.full(prev.shape, -1)
        rows[np.arange(len(events)), n] = events
        inputs = self._single_inputs(data, prev, n, np.array(lasts), data.ts[events], device)
        return Batch(**inputs, **self._targets(data, rows))

    def _single_inputs(self, data, prev, n, last, ts, device) -> dict[str, torch.Tensor]:
        """Request features only at the last position. The gap is to the truly last event."""
        at = np.arange(len(prev)), n
        request = np.zeros(prev.shape, bool)
        request[at] = True
        wide = np.broadcast_to(ts[:, None], prev.shape).copy()
        inputs = self._inputs(
            data, prev, wide, np.broadcast_to(device[:, None], prev.shape), request
        )
        gap = np.where(last >= 0, ts - data.end[last], 0.0).clip(0)
        inputs["context"][at[0], at[1], 1] = torch.as_tensor(np.log1p(gap) / 5, dtype=torch.float32)
        return inputs

    @staticmethod
    def _pack(pasts) -> tuple[np.ndarray, np.ndarray]:
        """Start token, then the past events, padded on the right. n is the last real position."""
        n = np.array([len(x) for x in pasts])
        prev = np.full((len(pasts), int(n.max(initial=0)) + 1), -1)
        for r, x in enumerate(pasts):
            prev[r, 1 : len(x) + 1] = x
        return prev, n

    def _targets(self, data: Interactions, rows: np.ndarray) -> dict[str, torch.Tensor]:
        real = rows >= 0
        value = np.ones(rows.shape)
        if self.cfg.weight_events:
            value = np.log1p(data.value[rows]) / self._value_scale
        return dict(
            target=torch.as_tensor(np.where(real, data.item[rows], -1)),
            value=torch.as_tensor(np.where(real, value, 0), dtype=torch.float32),
        )

    # ---- training

    def fit(self, train: Interactions, warm_start: EventModel | None = None) -> EventModel:
        cfg = self.cfg
        if cfg.shuffle_history and not cfg.single_target:
            raise ValueError("shuffle_history needs single_target, see _single_batch")
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        self.train = train
        self._value_scale = float(np.log1p(train.value).mean())
        genre = torch.tensor(train.items.genre)
        self.net = EventTransformer(
            cfg, train.items, len(train.items.genre_names), train.popularity() > 0
        )
        if warm_start is not None:
            self._warm_start(warm_start)
        hist = train.histories()
        users = np.array([u for u, h in enumerate(hist) if len(h) >= 1])
        place = np.empty(len(train), int)  # position of each event in its member's history
        for h in hist:
            place[h] = np.arange(len(h))
        n_rows = len(users) * (cfg.single_target or 1)
        steps = cfg.epochs * (n_rows // cfg.batch + 1)
        decay = [p for n, p in self.net.named_parameters() if p.dim() > 1]
        plain = [p for n, p in self.net.named_parameters() if p.dim() <= 1]
        opt = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": cfg.weight_decay},
                {"params": plain, "weight_decay": 0},
            ],
            lr=cfg.lr,
        )
        sched = warmup_and_decay(opt, cfg.lr, steps)
        self.losses: list[float] = []
        self.net.train()
        for _ in range(cfg.epochs):
            total = n = 0.0
            if cfg.single_target:
                order = rng.integers(0, len(train), n_rows)
            else:
                order = rng.permutation(users)
            for part in np.array_split(order, n_rows // cfg.batch + 1):
                if cfg.single_target:
                    b = self._single_batch(train, hist, part, place, rng)
                else:
                    b = self._train_batch(train, hist, part, rng)
                loss = self._loss(b, genre)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                total += loss.item()
                n += 1
            self.losses.append(total / n)
        self.net.eval()
        return self

    def _loss(self, b: Batch, genre: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        h = self.net.hidden(b)
        real = b.target >= 0
        weight = multi_token_weights(b.ts, cfg.half_life, cfg.horizon)
        weight = weight * b.value[:, None, :] * real[:, :, None]
        where = torch.nonzero(real)
        logits = self.net.catalog_logits(h[real], b.ts[real])
        logp = F.log_softmax(logits, -1)
        w = weight[where[:, 0], where[:, 1]]  # one row per real position, over later steps
        later = b.target[where[:, 0]].clamp(min=0)
        picked = logp.gather(1, later)
        picked = torch.where(w > 0, picked, 0.0)
        # A later title may be unreleased at request time. It is not a valid target then.
        ok = torch.isfinite(picked)
        w = w * ok
        loss = -(torch.where(ok, picked, 0.0) * w).sum() / w.sum()
        if cfg.genre_weight:
            value = b.value[real]
            aux = F.cross_entropy(self.net.genre(h[real]), genre[b.target[real]], reduction="none")
            loss = loss + cfg.genre_weight * (aux * value).sum() / value.sum()
        return loss

    def _warm_start(self, old: EventModel) -> None:
        """Incremental training: start from the previous weights (Part 4, Section 5).

        A title that is new since then starts from the average ID embedding of its three most
        similar older titles, plus small noise.
        """
        self.net.load_state_dict(
            {k: v for k, v in old.net.state_dict().items() if k != "has_id"}, strict=False
        )
        fresh = np.flatnonzero((self.net.has_id > 0).numpy() & (old.net.has_id == 0).numpy())
        known = np.flatnonzero((old.net.has_id > 0).numpy())
        if fresh.size == 0:
            return
        c = self.train.items.content_matrix
        near = known[np.argsort(-(c[fresh] @ c[known].T), axis=1)[:, :3]]
        with torch.no_grad():
            e = self.net.id.weight
            e[fresh] = e[near].mean(1) + 0.01 * torch.randn(len(fresh), e.shape[1]) * e.std()

    # ---- serving

    @torch.no_grad()
    def score_queries(self, q: Queries) -> np.ndarray:
        """Score the catalog as of ``q.as_of``, for the request that ``q`` describes."""
        self.net.eval()
        keep = self.cfg.window - 1  # one position is needed for the start token
        pasts = [r[r >= 0][-keep:] for r in q.rows]
        last = np.array([x[-1] if len(x) else -1 for x in pasts])
        if self.cfg.shuffle_history:
            rng = np.random.default_rng(self.cfg.seed)
            pasts = [rng.permutation(x) for x in pasts]
        prev, n = self._pack(pasts)
        if self.cfg.single_target:
            inputs = self._single_inputs(q.data, prev, n, last, q.as_of, q.device)
        else:
            # Inner positions carry the request of the event that followed, as in training.
            nxt = np.concatenate([prev[:, 1:], np.full((len(q), 1), -1)], 1)
            ts = np.where(nxt >= 0, q.data.ts[nxt], q.as_of[:, None])
            device = np.where(nxt >= 0, q.data.device[nxt], q.device[:, None])
            inputs = self._inputs(q.data, prev, ts, device, np.ones(prev.shape, bool))
        b = Batch(**inputs, target=torch.empty(0), value=torch.empty(0))
        h = self.net.hidden(b)[torch.arange(len(q)), torch.as_tensor(n)]
        as_of = torch.tensor(q.as_of, dtype=torch.float32)
        logits = self.net.catalog_logits(h, as_of, torch.tensor(q.shown_at, dtype=torch.float32))
        if self.cfg.features == "id":
            logits = logits.masked_fill(self.net.has_id[None] == 0, -1e6)
        return logits.clamp(min=-1e6).numpy()

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())


def sampled_softmax_loss(
    h: torch.Tensor,
    target: torch.Tensor,
    item_table: torch.Tensor,
    n_negatives: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Cross-entropy against shared uniform negatives. Cost grows with n_negatives, not the catalog.

    ``EventModel`` uses the full softmax, because 1,000 titles are cheap. With millions of titles
    this is the output layer that you need (Part 4, Section 6).

    Uniform sampling gives every negative the same log Q, so the correction is one constant on
    the negatives: + log(catalog size - 1) - log(n_negatives).
    """
    n = len(item_table)
    neg = torch.randint(n, (n_negatives,), generator=generator)
    pos_logit = (h * item_table[target]).sum(-1, keepdim=True)
    neg_logit = h @ item_table[neg].T + np.log((n - 1) / n_negatives)
    neg_logit = neg_logit.masked_fill(neg[None] == target[:, None], float("-inf"))
    logits = torch.cat([pos_logit, neg_logit], 1)
    return F.cross_entropy(logits, torch.zeros(len(h), dtype=torch.long))
