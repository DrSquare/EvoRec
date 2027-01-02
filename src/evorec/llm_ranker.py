"""An LLM-style ranker in the spirit of GenRec (Part 5, Section 1).

Verbalize the history, read it once, score every title in the catalog.

The backbone here is a word-level transformer of about 0.1M parameters, trained from scratch, so
that both phases run on a laptop. It shows how the pieces fit together. It cannot show what a
pretrained LLM knows about films, which is a large part of the reason to use one. ``HFBackbone``
at the end of the file reads the same prompts with an open-weight model and trains only a ranking
head on top (see examples/part5_pretrained_llm.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data.interactions import Interactions, ItemTable
from .sequence import Block, warmup_and_decay
from .serving import Queries

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
PAD, UNK, RANK = "<pad>", "<unk>", "<rank>"
SLACK = 24  # words


def day_part(ts: float) -> list[str]:
    hour = ts % 24
    part = "night" if hour < 6 else "noon" if hour < 15 else "evening" if hour < 20 else "late"
    return [DAYS[int(ts // 24) % 7], part]


def gap_word(hours: float) -> str:
    return "same-day" if hours < 12 else "next-day" if hours < 36 else "days-later"


class Verbalizer:
    """Context engineering: decide what goes into a limited prompt.

    * A finished title is written in full, an unfinished one keeps only its genre and topic. A
      title that is still running at request time is only "started".
    * A play below ``min_minutes`` is noise and is dropped.
    * Another episode of the same series costs three words, so a binge does not fill the prompt.
      The episode number stays. Without it the model cannot know which episode comes next.
    * If the budget is short, whole events are dropped, oldest first.
    """

    def __init__(self, items: ItemTable, min_minutes: float = 3.0, episode_number: bool = True):
        self.min_minutes = min_minutes
        number = [re.search(r" E(\d+)$", t) for t in items.title]
        self.episode = [[f"e{m.group(1)}"] if m and episode_number else [] for m in number]
        self.series = items.series
        self.tags = [t.split()[:2] for t in items.text]
        self.name = [
            re.findall(r"[a-z0-9'-]+", re.sub(r" E\d+$", "", t).lower()) for t in items.title
        ]
        self.text = [t.split() for t in items.text]

    def event(self, data: Interactions, row: int, previous: int | None, now: float) -> list[str]:
        """What is known at time ``now`` about one event."""
        i = data.item[row]
        known = data.end[row] <= now
        done = known and data.finished[row]
        action = "finished" if done else "tried" if known else "started"
        if previous is not None and self.series[i] >= 0:
            if self.series[i] == self.series[data.item[previous]]:
                return [action, "same-series", *self.episode[i]]
        words = [action, *self.tags[i]]
        return words + self.name[i] + self.episode[i] if done or not known else words

    def request(self, ts: float, last_end: float | None) -> list[str]:
        gap = ["first-visit"] if last_end is None else [gap_word(ts - last_end)]
        return [*day_part(ts), *gap, RANK]

    def blocks(
        self, data: Interactions, rows: np.ndarray, as_of: float = np.inf
    ) -> tuple[list[list[str]], list[int]]:
        """One block per kept event: its request, the rank marker, then what happened.

        An outcome is written as it was known at the next request, or at ``as_of`` for the last
        event. A short play counts as noise only once it has ended.
        """
        out, kept, previous = [], [], None
        for k, row in enumerate(rows):
            now = data.ts[rows[k + 1]] if k + 1 < len(rows) else as_of
            if data.end[row] <= now and data.value[row] < self.min_minutes:
                continue
            last_end = None if previous is None else data.end[previous]
            request = self.request(data.ts[row], last_end)
            out.append(request + self.event(data, row, previous, now))
            kept.append(int(row))
            previous = row
        return out, kept

    def prompt(self, data: Interactions, rows: np.ndarray, as_of: float, budget: int) -> list[str]:
        """History, then the current request. The last word is always the rank marker."""
        blocks, kept = self.blocks(data, rows, as_of)
        now = self.request(as_of, data.end[kept[-1]] if kept else None)
        room, start = budget - len(now), len(blocks)
        while start > 0 and len(blocks[start - 1]) <= room:
            start -= 1
            room -= len(blocks[start])
        return [w for b in blocks[start:] for w in b] + now

    def title_sentence(self, i: int) -> list[str]:
        return ["title", *self.name[i], *self.episode[i], "is", *self.text[i]]


class WordLM(nn.Module):
    """A small causal language model. ``forward`` is the prefill pass: read, do not write."""

    def __init__(self, vocab: int, max_words: int, dim=64, layers=2, heads=2, dropout=0.1):
        super().__init__()
        self.word = nn.Embedding(vocab, dim, padding_idx=0)
        self.position = nn.Embedding(max_words, dim)
        for e in (self.word, self.position):
            nn.init.normal_(e.weight, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)

    def forward(self, words: torch.Tensor) -> torch.Tensor:
        x = self.word(words) + self.position(torch.arange(words.shape[1]))
        x = self.drop(x)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)

    def next_word_logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.word.weight.T


class CatalogHead(nn.Module):
    """Prompt summary times title vector, for catalog titles only.

    This is the two-tower score of Part 3 with a larger user tower. Because the output has one
    entry per catalog title, the model has no way to recommend a title that does not exist.
    """

    def __init__(self, n_items: int, dim: int, trained: np.ndarray, id_dropout: float = 0.1):
        super().__init__()
        self.title = nn.Embedding(n_items, dim)
        nn.init.normal_(self.title.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(n_items))
        self.read = nn.Linear(dim, dim)
        self.query = nn.Linear(dim, dim)
        self.id_dropout = id_dropout
        self.register_buffer("has_id", torch.as_tensor(trained.astype(np.float32)))

    def forward(self, summary: torch.Tensor, title_text: torch.Tensor) -> torch.Tensor:
        """title_text: one vector per title, read from its metadata by the backbone."""
        keep = self.has_id
        if self.training:
            keep = keep * (torch.rand_like(keep) > self.id_dropout)
        vectors = self.title.weight * keep[:, None] + self.read(title_text)
        return self.query(summary) @ vectors.T + self.bias * keep


@dataclass(frozen=True)
class LLMRankerConfig:
    dim: int = 64
    layers: int = 2
    heads: int = 2
    dropout: float = 0.1
    budget: int = 160  # words in a prompt
    episode_number: bool = True  # see Verbalizer
    phase1_epochs: int = 4  # next-word prediction on Heron text; 0 skips the phase
    phase2_epochs: int = 12  # reward-weighted ranking
    label_share: float = 1.0  # share of members whose plays are used in Phase 2
    reward_finished: float = 1.0
    reward_partial: float = 0.3
    batch: int = 32
    lr: float = 2e-3
    seed: int = 0


class LLMRanker:
    def __init__(self, config: LLMRankerConfig | None = None, **overrides):
        self.cfg = replace(config or LLMRankerConfig(), **overrides)

    # ---- text to numbers

    def _build_vocab(self, items: ItemTable) -> None:
        self.verbalizer = Verbalizer(items, episode_number=self.cfg.episode_number)
        v = self.verbalizer
        words = [w for i in range(len(items)) for w in v.title_sentence(i)]
        control = [
            *DAYS, "night", "noon", "evening", "late", "same-day", "next-day", "days-later",
            "first-visit", "finished", "tried", "started", "same-series",
        ]  # fmt: skip
        self.vocab = {w: j for j, w in enumerate([PAD, UNK, RANK, *control])}
        for w in words:
            self.vocab.setdefault(w, len(self.vocab))

    def _ids(self, words: list[str]) -> list[int]:
        return [self.vocab.get(w, 1) for w in words]

    def _pad(self, rows: list[list[int]]) -> torch.Tensor:
        t = max(map(len, rows))
        return torch.as_tensor([r + [0] * (t - len(r)) for r in rows])

    def _training_text(self, train: Interactions, rows: np.ndarray, rng):
        """A random run of whole events, with the label at each rank marker.

        A run may exceed the serving budget by ``SLACK`` words. At serving time the rank marker is
        the last word of a full prompt. If training stopped at the same length, no marker would
        ever sit in the last few positions, because the words of its own event must still follow.
        """
        limit = self.cfg.budget + SLACK
        blocks, kept = self.verbalizer.blocks(train, rows)
        size = np.array([len(b) for b in blocks])
        if size.sum() > limit:
            start = rng.integers(0, len(blocks))
            stop = start + int((size[start:].cumsum() <= limit).sum())
            while start > 0 and size[start - 1 : stop].sum() <= limit:
                start -= 1
            blocks, kept = blocks[start:stop], kept[start:stop]
        return [w for b in blocks for w in b], kept

    # ---- training

    def fit(self, train: Interactions) -> LLMRanker:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        self.train = train
        self._build_vocab(train.items)
        n = len(train.items)
        self.lm = WordLM(
            len(self.vocab), cfg.budget + SLACK, cfg.dim, cfg.layers, cfg.heads, cfg.dropout
        )
        self.head = CatalogHead(n, cfg.dim, train.popularity() > 0)
        v = self.verbalizer
        text = [self._ids(v.name[i] + v.episode[i] + v.text[i]) for i in range(n)]
        self.title_words = self._pad(text)
        self.release = torch.as_tensor(train.items.release, dtype=torch.float32)
        hist = [r for r in train.histories() if len(r)]
        self.phase1_loss = self._phase1(train, hist, rng) if cfg.phase1_epochs else []
        labeled = rng.permutation(len(hist))[: max(1, round(cfg.label_share * len(hist)))]
        self.phase2_loss = self._phase2(train, [hist[j] for j in labeled], rng)
        self.lm.eval()
        self.head.eval()
        return self

    def _epochs(self, params, n_rows: int, epochs: int, rng, step_loss) -> list[float]:
        cfg = self.cfg
        steps = epochs * (n_rows // cfg.batch + 1)
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.01)
        sched = warmup_and_decay(opt, cfg.lr, steps)
        out = []
        for _ in range(epochs):
            total = 0.0
            parts = np.array_split(rng.permutation(n_rows), n_rows // cfg.batch + 1)
            for part in parts:
                loss = step_loss(part)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                total += loss.item()
            out.append(total / len(parts))
        return out

    def _phase1(self, train, hist, rng) -> list[float]:
        """Domain adaptation: predict the next word of histories and of title metadata.

        The metadata of upcoming titles is included, because Heron knows it before the release.
        """
        titles = [self._ids(self.verbalizer.title_sentence(i)) for i in range(len(train.items))]
        n_hist = len(hist)

        def step_loss(part):
            rows = [
                self._ids(self._training_text(train, hist[j], rng)[0])
                if j < n_hist
                else titles[j - n_hist]
                for j in part
            ]
            x = self._pad([r for r in rows if len(r) > 1])
            logits = self.lm.next_word_logits(self.lm(x[:, :-1]))
            return F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten(), ignore_index=0)

        self.lm.train()
        params = list(self.lm.parameters())
        return self._epochs(params, n_hist + len(titles), self.cfg.phase1_epochs, rng, step_loss)

    def _phase2(self, train, hist, rng) -> list[float]:
        """Post-training for ranking: a softmax over the catalog at every rank marker.

        Each example is weighted by a reward. Finishing a title stands in for satisfaction here.
        In production this is the most consequential choice in the file.
        """
        cfg = self.cfg
        marker = self.vocab[RANK]

        def step_loss(part):
            text, rows = [], []
            for j in part:
                words, kept = self._training_text(train, hist[j], rng)
                if kept:
                    text.append(self._ids(words))
                    rows += kept
            x = self._pad(text)
            h = self.lm(x)[x == marker]  # row-major order, the same as ``rows``
            rows = np.array(rows)
            logits = self._score(h, torch.tensor(train.ts[rows], dtype=torch.float32))
            reward = np.where(train.finished[rows], cfg.reward_finished, cfg.reward_partial)
            w = torch.as_tensor(reward, dtype=torch.float32)
            loss = F.cross_entropy(logits, torch.as_tensor(train.item[rows]), reduction="none")
            return (loss * w).sum() / w.sum()

        self.lm.train()
        self.head.train()
        params = [*self.lm.parameters(), *self.head.parameters()]
        return self._epochs(params, len(hist), cfg.phase2_epochs, rng, step_loss)

    def _score(self, summary: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
        mask = (self.title_words > 0).float()[..., None]
        text = (self.lm.word(self.title_words) * mask).sum(1) / mask.sum(1)
        logits = self.head(summary, text)
        return logits.masked_fill(self.release[None] > ts[:, None], float("-inf"))

    # ---- serving

    @torch.no_grad()
    def score_queries(self, q: Queries, budget: int | None = None) -> np.ndarray:
        budget = min(budget or self.cfg.budget, self.cfg.budget)
        prompts = [
            self._ids(self.verbalizer.prompt(q.data, r[r >= 0], t, budget))
            for r, t in zip(q.rows, q.as_of)
        ]
        x = self._pad(prompts)
        last = torch.as_tensor([len(p) - 1 for p in prompts])
        h = self.lm(x)[torch.arange(len(prompts)), last]
        out = self._score(h, torch.tensor(q.shown_at, dtype=torch.float32))
        return out.clamp(min=-1e6).numpy()


class HFBackbone:
    """Read prompts with an open-weight LLM from Hugging Face and return one vector per prompt.

    Usage (needs ``pip install transformers``, a download, and preferably a GPU):

        backbone = HFBackbone.from_pretrained("Qwen/Qwen2.5-0.5B")
        x_train = backbone.encode(train_prompts)     # one prefill pass per prompt, no decoding
        head = fit_catalog_head(x_train, train_labels, n_items)

    Only the head is trained here, which is the cheapest way to test whether the text carries a
    signal. GenRec also adapts the backbone itself (Phases 1 and 2).
    """

    def __init__(self, model, tokenizer, device: str = "cpu"):
        self.model, self.tokenizer, self.device = model.to(device).eval(), tokenizer, device
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.tokenizer.truncation_side = "left"  # drop the oldest history, keep the request

    @classmethod
    def from_pretrained(cls, name: str, device: str = "cpu") -> HFBackbone:
        from transformers import AutoModel, AutoTokenizer

        return cls(AutoModel.from_pretrained(name), AutoTokenizer.from_pretrained(name), device)

    @torch.no_grad()
    def encode(self, prompts: list[str], batch: int = 16, max_length: int = 1700) -> np.ndarray:
        out = []
        for i in range(0, len(prompts), batch):
            t = self.tokenizer(
                prompts[i : i + batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(self.device)
            h = self.model(**t).last_hidden_state
            last = t["attention_mask"].sum(1) - 1
            out.append(h[torch.arange(len(h), device=h.device), last].float().cpu().numpy())
        return np.concatenate(out)


def fit_catalog_head(
    x: np.ndarray,
    label: np.ndarray,
    n_items: int,
    weight: np.ndarray | None = None,
    epochs: int = 200,
    lr: float = 0.01,
    l2: float = 1e-3,
    seed: int = 0,
):
    """Reward-weighted softmax over the catalog on frozen prompt vectors.

    Returns a function that maps prompt vectors to one score per title.
    """
    torch.manual_seed(seed)
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = torch.as_tensor((x - mean) / std, dtype=torch.float32)
    y = torch.as_tensor(label)
    w = torch.ones(len(y)) if weight is None else torch.as_tensor(weight, dtype=torch.float32)
    head = nn.Linear(z.shape[1], n_items)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=l2)
    for _ in range(epochs):
        loss = (F.cross_entropy(head(z), y, reduction="none") * w).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score(new_x: np.ndarray) -> np.ndarray:
        return head(torch.as_tensor((new_x - mean) / std, dtype=torch.float32)).numpy()

    return score
