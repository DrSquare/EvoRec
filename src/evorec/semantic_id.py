"""Semantic IDs and generative retrieval (Part 4, Section 5), after TIGER (Rajput et al., 2023).

TIGER learns its codes with a residual-quantized autoencoder (RQ-VAE). This version uses residual
k-means, a simpler method with the same coarse-to-fine structure. The generator is a small
decoder-only transformer over codes, where TIGER uses an encoder-decoder.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data.interactions import Interactions
from .sequence import Block
from .serving import Queries


class ResidualQuantizer:
    """Level 1 clusters the vectors, level 2 clusters what level 1 missed, and so on.

    A last digit numbers the titles that share all earlier codes, so that every ID is unique. It
    is a tie-breaker without a meaning, which matters for new titles (see GenerativeRetriever).
    """

    def __init__(self, n_levels: int = 3, n_codes: int = 16, seed: int = 0):
        self.n_levels, self.n_codes, self.seed = n_levels, n_codes, seed

    def fit(self, vectors: np.ndarray) -> ResidualQuantizer:
        from sklearn.cluster import KMeans

        residual = np.asarray(vectors, float).copy()
        self.codebooks: list[np.ndarray] = []
        self.errors = [float((residual**2).sum(1).mean())]
        for level in range(self.n_levels):
            km = KMeans(self.n_codes, n_init=5, random_state=self.seed + level).fit(residual)
            self.codebooks.append(km.cluster_centers_)
            residual -= km.cluster_centers_[km.labels_]
            self.errors.append(float((residual**2).sum(1).mean()))
        return self

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Codes without the last, disambiguating digit. Works for titles unseen in ``fit``."""
        residual = np.asarray(vectors, float).copy()
        out = np.empty((len(residual), self.n_levels), int)
        for level, book in enumerate(self.codebooks):
            d = (residual**2).sum(1)[:, None] - 2 * residual @ book.T + (book**2).sum(1)[None]
            out[:, level] = d.argmin(1)
            residual -= book[out[:, level]]
        return out

    def assign(self, vectors: np.ndarray) -> np.ndarray:
        """Unique IDs for a catalog: titles x (n_levels + 1)."""
        codes = self.encode(vectors)
        used: dict[tuple, int] = {}
        last = np.empty(len(codes), int)
        for r, c in enumerate(map(tuple, codes)):
            last[r] = used.get(c, 0)
            used[c] = last[r] + 1
        return np.column_stack([codes, last])


def shared_prefix(a, b) -> int:
    """Mystery A (5, 25, 78) and Mystery D (5, 25, 55) share a prefix of length 2."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class CodeTrie:
    """The set of code prefixes that lead to a title in the catalog."""

    def __init__(self, ids: np.ndarray, eligible: np.ndarray | None = None):
        self.next: dict[tuple, set[int]] = {}
        self.leaf: dict[tuple, int] = {}
        for item, code in enumerate(map(tuple, ids.tolist())):
            if eligible is not None and not eligible[item]:
                continue
            for d in range(len(code)):
                self.next.setdefault(code[:d], set()).add(code[d])
            self.leaf[code] = item

    def allowed(self, prefix: tuple) -> set[int]:
        return self.next.get(prefix, set())


class CodeLM(nn.Module):
    """Causal transformer over the flattened codes of a history."""

    def __init__(self, sizes: list[int], max_titles: int, dim=64, layers=2, heads=2, dropout=0.1):
        super().__init__()
        self.sizes = sizes
        self.offset = np.concatenate([[0], np.cumsum(sizes)])  # each level has its own tokens
        self.levels = len(sizes)
        self.start = int(self.offset[-1])
        self.token = nn.Embedding(self.start + 1, dim)
        self.level = nn.Embedding(self.levels, dim)
        self.title_pos = nn.Embedding(max_titles + 1, dim)
        for e in (self.token, self.level, self.title_pos):
            nn.init.normal_(e.weight, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, self.start)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Logits for the next code. Position p predicts level p mod levels."""
        p = torch.arange(tokens.shape[1])
        x = self.token(tokens) + self.level(p % self.levels) + self.title_pos(p // self.levels)
        x = self.drop(x)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


@dataclass(frozen=True)
class Beams:
    """Top generated code tuples per query, with log-probabilities. item is -1 if invalid."""

    codes: np.ndarray  # queries x beams x levels
    log_prob: np.ndarray
    item: np.ndarray


class GenerativeRetriever:
    """Generate the codes of the next title one at a time, then look the title up.

    A new title inherits what the model knows about its prefix, but its last digit is only a
    counter that never occurred in training, so the model gives it almost no probability. For
    titles without a training event, ``generate`` therefore replaces the learned probability of
    the last digit by an equal share within the prefix. TIGER handles the same problem with a rule
    that admits unseen items whose first codes match. Set ``share_last_digit=False`` to see what
    happens without it.
    """

    def __init__(
        self,
        n_levels: int = 3,
        n_codes: int = 16,
        max_titles: int = 20,
        dim: int = 64,
        epochs: int = 30,
        batch: int = 128,
        lr: float = 2e-3,
        n_beams: int = 50,
        content_dim: int = 32,
        share_last_digit: bool = True,
        seed: int = 0,
    ):
        self.n_levels, self.n_codes, self.max_titles, self.dim = n_levels, n_codes, max_titles, dim
        self.epochs, self.batch, self.lr, self.n_beams = epochs, batch, lr, n_beams
        self.content_dim, self.seed = content_dim, seed
        self.share_last_digit = share_last_digit

    def fit(self, train: Interactions) -> GenerativeRetriever:
        from sklearn.decomposition import TruncatedSVD

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.unseen = train.popularity() == 0
        c = train.items.content_matrix
        k = min(self.content_dim, min(c.shape) - 1)
        self.vectors = TruncatedSVD(k, random_state=self.seed).fit_transform(c)
        self.quantizer = ResidualQuantizer(self.n_levels, self.n_codes, self.seed).fit(self.vectors)
        self.ids = self.quantizer.assign(self.vectors)
        sizes = [self.n_codes] * self.n_levels + [int(self.ids[:, -1].max()) + 1]
        self.lm = CodeLM(sizes, self.max_titles, self.dim)
        self.tokens = self.ids + self.lm.offset[:-1]
        hist = [train.item[r] for r in train.histories() if len(r)]
        opt = torch.optim.AdamW(self.lm.parameters(), lr=self.lr, weight_decay=0.01)
        n = self.max_titles
        self.lm.train()
        self.losses = []
        for _ in range(self.epochs):
            total = 0.0
            parts = np.array_split(rng.permutation(len(hist)), len(hist) // self.batch + 1)
            for part in parts:
                rows = []
                for h in part:
                    items = hist[h]
                    if len(items) > n:
                        s = rng.integers(0, len(items) - n + 1)
                        items = items[s : s + n]
                    rows.append(self.tokens[items].ravel())
                t = max(map(len, rows))
                y = np.full((len(rows), t), -100)
                for r, row in enumerate(rows):
                    y[r, : len(row)] = row
                x = np.concatenate([np.full((len(rows), 1), self.lm.start), y[:, :-1]], 1)
                x = np.where(x < 0, self.lm.start, x)
                logits = self._by_level(self.lm(torch.as_tensor(x)))
                loss = F.cross_entropy(logits.flatten(0, 1), torch.as_tensor(y).flatten())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.lm.parameters(), 1.0)
                opt.step()
                total += loss.item()
            self.losses.append(total / len(parts))
        self.lm.eval()
        return self

    def _by_level(self, logits: torch.Tensor) -> torch.Tensor:
        """Block codes of the wrong level: level 2 can only emit level-2 codes."""
        level = torch.arange(logits.shape[1]) % self.lm.levels
        lo = torch.as_tensor(self.lm.offset[:-1])[level][:, None]
        hi = torch.as_tensor(self.lm.offset[1:])[level][:, None]
        code = torch.arange(logits.shape[2])[None]
        return logits.masked_fill(((code < lo) | (code >= hi))[None], float("-inf"))

    @torch.no_grad()
    def generate(
        self, items: np.ndarray, n_beams: int | None = None, trie: CodeTrie | None = None
    ) -> Beams:
        """Beam search from each history (padded with -1 on the left).

        With ``trie``, every step is limited to prefixes that exist, so no invalid ID can appear.
        Without it, the model may emit a code tuple that matches no title.
        """
        n_beams = n_beams or self.n_beams
        lookup = {tuple(c): i for i, c in enumerate(self.ids.tolist())}
        levels = self.lm.levels
        codes = np.zeros((len(items), n_beams, levels), int)
        prob = np.full((len(items), n_beams), -np.inf)
        found = np.full((len(items), n_beams), -1)
        for q, row in enumerate(items):
            hist = row[row >= 0][-(self.max_titles - 1) :]
            prompt = np.concatenate([[self.lm.start], self.tokens[hist].ravel()]).astype(int)
            beams, score = [()], torch.zeros(1)
            for level in range(levels):
                x = np.stack(
                    [np.r_[prompt, np.array(b, int) + self.lm.offset[: len(b)]] for b in beams]
                )
                lo, hi = self.lm.offset[level], self.lm.offset[level + 1]
                logp = F.log_softmax(self.lm(torch.as_tensor(x.astype(int)))[:, -1, lo:hi], -1)
                if trie is not None:
                    ok = torch.zeros_like(logp, dtype=torch.bool)
                    for b, prefix in enumerate(beams):
                        ok[b, list(trie.allowed(prefix))] = True
                    logp = logp.masked_fill(~ok, float("-inf"))
                    if level == levels - 1 and self.share_last_digit:
                        logp = self._share_last_digit(logp, beams, trie)
                total = (score[:, None] + logp).flatten()
                best, where = total.topk(min(n_beams, total.numel()))
                alive = torch.isfinite(best)
                best, where = best[alive], where[alive]
                width = hi - lo
                beams = [beams[w // width] + (w % width,) for w in where.tolist()]
                score = best
            m = len(beams)
            codes[q, :m] = beams
            prob[q, :m] = score.numpy()
            found[q, :m] = [lookup.get(b, -1) for b in beams]
        return Beams(codes, prob, found)

    def _share_last_digit(self, logp: torch.Tensor, prefixes: list, trie: CodeTrie):
        """Give unseen titles 1/n of their prefix, and rescale the others to fill the rest."""
        out = logp.clone()
        for b, prefix in enumerate(prefixes):
            digits = np.array(sorted(trie.allowed(prefix)))
            new = self.unseen[[trie.leaf[(*prefix, d)] for d in digits.tolist()]]
            n = len(digits)
            out[b, digits[new]] = -float(np.log(n))
            if new.any() and not new.all():
                old = torch.as_tensor(digits[~new])
                room = float(np.log((~new).sum() / n))
                out[b, old] = torch.log_softmax(logp[b, old], 0) + room
        return out

    def _dense(self, beams: Beams) -> np.ndarray:
        """Titles outside the beam get one shared floor, i.e., they are tied at the bottom."""
        out = np.full((len(beams.item), len(self.ids)), -1e6)
        q, b = np.nonzero(beams.item >= 0)
        out[q, beams.item[q, b]] = beams.log_prob[q, b]
        return out

    def score_queries(self, q: Queries) -> np.ndarray:
        return self._dense(self.generate(q.items, trie=CodeTrie(self.ids)))


def rerank_with_reward(
    beams: Beams, reward: Callable[[int, np.ndarray], np.ndarray], n_final: int
) -> np.ndarray:
    """Generate several candidates, then keep the ones that a reward model prefers.

    OneRec's larger gains came after adding a selection step of this kind (Part 4, Section 7).
    reward(query, titles) returns one number per title, or -inf to forbid it. Missing slots are -1.
    """
    out = np.full((len(beams.item), n_final), -1)
    for q, items in enumerate(beams.item):
        valid = items[items >= 0]
        value = reward(q, valid)
        order = np.argsort(-value, kind="stable")[:n_final]
        best = valid[order[np.isfinite(value[order])]]
        out[q, : len(best)] = best
    return out
