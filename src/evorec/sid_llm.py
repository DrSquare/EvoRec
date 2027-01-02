"""One generative model for search and recommendation (Part 6), after Shopify's SID-LLM.

Kangaspunta et al. (2026) cast search, personalized search, and recommendation as writing the
semantic IDs (SIDs) of products. This module has the pieces that Part 6 discusses:

* Section 3: SIDs shared by near-duplicates (``SIDIndex``), how unique they are (``uniqueness``,
  ``id_purity``), whether products bought for the same query share prefixes (``resnik_bits``),
  and two ways to
  turn an ID into products (``resolve_top_quality``, ``resolve_joint``).
* Section 4: history compression (``compress_history``), discovery streams
  (``discovery_flags``), and token versus loss-token shares (``token_shares``).
* Section 6: autoregressive and multi-token decoding under a catalog index, and re-scoring the
  multi-token candidates in one batched pass (``SIDGenerator``).
* Sections 2 and 7: OneDCG (``one_dcg``) and incremental pool recall (``incremental_pool_recall``).

The generator is a two-layer transformer trained from scratch, not an LLM. It has no general
language knowledge, and its latency on a laptop CPU says nothing about a 2.6B model on a GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .sequence import Block, warmup_and_decay

# ---- Section 3: semantic IDs that near-duplicates share


def rq_kmeans(
    vectors: np.ndarray, n_levels: int = 3, n_codes: int = 16, fit_on=None, seed: int = 0
) -> np.ndarray:
    """Residual k-means codes, products x levels, without a disambiguating last digit.

    ``fit_on`` selects the rows that fit the codebooks (Shopify used the top 25M products by
    GMV). Every product is then assigned to its nearest centroid at each level.
    """
    from .semantic_id import ResidualQuantizer

    rows = slice(None) if fit_on is None else np.asarray(fit_on)
    q = ResidualQuantizer(n_levels, n_codes, seed).fit(np.asarray(vectors)[rows])
    return q.encode(vectors)


def add_counter(codes: np.ndarray) -> np.ndarray:
    """Append a last digit that numbers products sharing a code, so that every ID is unique.

    This is the TIGER-style choice of Part 4. It buys uniqueness with a digit that carries no
    meaning.
    """
    seen: dict[tuple, int] = {}
    last = np.empty(len(codes), int)
    for r, c in enumerate(map(tuple, codes.tolist())):
        last[r] = seen.get(c, 0)
        seen[c] = last[r] + 1
    return np.column_stack([codes, last])


def uniqueness(codes: np.ndarray) -> float:
    """Distinct IDs as a share of products (Shopify reports 30.4% for its final tokenizer)."""
    return len({tuple(c) for c in codes.tolist()}) / len(codes)


def resnik_bits(codes: np.ndarray, groups: Sequence[Sequence[int]]) -> float:
    """Mean information content of the longest shared prefix, over pairs within each group.

    groups: products purchased for the same query. A pair that shares a prefix covering a
    fraction p of the catalog scores -log2(p); a pair with different first codes scores 0. Each
    group with at least two products gets equal weight, as in Appendix D.1 of the report.
    """
    keys = [tuple(c) for c in codes.tolist()]
    count: dict[tuple, int] = {}
    for k in keys:
        for d in range(len(k) + 1):
            count[k[:d]] = count.get(k[:d], 0) + 1
    n, out = len(keys), []
    for g in groups:
        g = sorted(set(g))
        if len(g) < 2:
            continue
        s = []
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = keys[g[i]], keys[g[j]]
                d = 0
                while d < len(a) and a[d] == b[d]:
                    d += 1
                s.append(-np.log2(count[a[:d]] / n))
        out.append(np.mean(s))
    return float(np.mean(out)) if out else float("nan")


def id_purity(codes: np.ndarray, product: np.ndarray) -> dict[str, float]:
    """How IDs relate to the products that buyers distinguish.

    product: the true product of each listing (near-duplicates share it). ``merged`` is the share
    of listings whose ID also covers another product. ``split`` is the share of products with
    several listings whose listings received different IDs. Shopify's argument favors a small
    ``split`` (substitutes share an ID); a large ``merged`` means the ID is too coarse to name
    what the buyer asked for.
    """
    keys = [tuple(c) for c in np.asarray(codes).tolist()]
    product = np.asarray(product)
    per_id: dict[tuple, set] = {}
    per_product: dict[int, set] = {}
    for k, p in zip(keys, product.tolist()):
        per_id.setdefault(k, set()).add(p)
        per_product.setdefault(p, set()).add(k)
    merged = np.mean([len(per_id[k]) > 1 for k in keys])
    counts = np.bincount(product)
    multi = [p for p, ids in per_product.items() if counts[p] > 1]
    split = np.mean([len(per_product[p]) > 1 for p in multi]) if multi else float("nan")
    return {"merged": float(merged), "split": float(split)}


class SIDIndex:
    """Which products each ID covers, and which code prefixes are valid in each market.

    An ID is valid in a market if at least one of its products is sold there, as in Shopify's
    catalog index (Part 6, Section 6). Decoding under this index cannot produce an invalid ID.
    """

    def __init__(self, codes: np.ndarray, sold_in: np.ndarray):
        self.codes = np.asarray(codes)
        self.levels = self.codes.shape[1]
        self.members: dict[tuple, np.ndarray] = {}
        for p, c in enumerate(map(tuple, self.codes.tolist())):
            self.members.setdefault(c, []).append(p)
        self.members = {k: np.array(v) for k, v in self.members.items()}
        self.sold_in = np.asarray(sold_in, bool)
        self._next: list[dict[tuple, np.ndarray]] = []
        for m in range(self.sold_in.shape[1]):
            nxt: dict[tuple, set] = {}
            for sid, items in self.members.items():
                if self.sold_in[items, m].any():
                    for d in range(self.levels):
                        nxt.setdefault(sid[:d], set()).add(sid[d])
            self._next.append({k: np.array(sorted(v)) for k, v in nxt.items()})

    def allowed(self, prefix: tuple, market: int) -> np.ndarray:
        return self._next[market].get(tuple(prefix), np.array([], int))

    def eligible(self, sid: tuple, market: int) -> np.ndarray:
        items = self.members.get(tuple(sid), np.array([], int))
        return items[self.sold_in[items, market]]


def resolve_top_quality(sids, index: SIDIndex, market: int, quality: np.ndarray, k: int):
    """One product per ID: the eligible product with the highest static quality (search)."""
    out = []
    for sid in sids:
        items = index.eligible(tuple(sid), market)
        if len(items):
            best = int(items[np.argmax(quality[items])])
            if best not in out:
                out.append(best)
        if len(out) == k:
            break
    return np.array(out, int)


def resolve_joint(
    sids, log_prob, index: SIDIndex, market: int, popularity: np.ndarray, k: int
) -> np.ndarray:
    """Rank products by log p(s | u) + log p(i | s) (recommendation, Part 6, Section 3).

    p(i | s) is the product's share of popularity among the eligible products of its ID, so a
    confident ID can contribute several products, and a product is never counted twice.
    """
    item, score = [], []
    for sid, lp in zip(sids, log_prob):
        items = index.eligible(tuple(sid), market)
        if not len(items):
            continue
        pop = popularity[items].astype(float)
        item.extend(items.tolist())
        score.extend((lp + np.log(pop / pop.sum())).tolist())
    order = np.argsort(-np.array(score), kind="stable")
    out = []
    for j in order:
        if item[j] not in out:
            out.append(item[j])
        if len(out) == k:
            break
    return np.array(out, int)


# ---- Section 4: what goes into the prompt, and what carries the loss


def compress_history(
    age_days: np.ndarray, action: np.ndarray, click_days: float = 30, other_days: float = 90
) -> np.ndarray:
    """Keep clicks up to 30 days old, carts and other events up to 90 days, purchases always.

    action: 0 click, 1 cart, 2 purchase. Returns a boolean mask of events to keep.
    """
    age, act = np.asarray(age_days, float), np.asarray(action)
    keep = np.where(act == 0, age <= click_days, age <= other_days)
    return keep | (act == 2)


def discovery_flags(events: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Mark purchases of a new product, from a new merchant, or in a new category.

    "New" means that the buyer had no event with it before the session of the purchase. A click
    in the same session does not count as history, because a buyer usually clicks a product
    right before buying it. Without a ``session`` column, only strictly earlier rows count.
    events must be sorted by time and have columns buyer, product, action. Returns three
    boolean columns, one row per event.
    """
    product = events["product"].to_numpy()
    merchant = products["merchant"].to_numpy()[product]
    category = products["category"].to_numpy()[product]
    session = events["session"].to_numpy() if "session" in events else np.arange(len(events))
    flags = np.zeros((len(events), 3), bool)
    seen: dict[int, tuple[set, set, set]] = {}
    current: dict[int, tuple[object, list]] = {}  # buyer -> (session, rows not yet in history)
    for r, (b, a) in enumerate(zip(events["buyer"].to_numpy(), events["action"].to_numpy())):
        b = int(b)
        s = seen.setdefault(b, (set(), set(), set()))
        sess, pending = current.get(b, (None, []))
        if sess != session[r]:
            for q in pending:
                s[0].add(int(product[q]))
                s[1].add(int(merchant[q]))
                s[2].add(int(category[q]))
            sess, pending = session[r], []
        if a == 2:
            flags[r] = [product[r] not in s[0], merchant[r] not in s[1], category[r] not in s[2]]
        pending.append(r)
        current[b] = (sess, pending)
    return pd.DataFrame(flags, columns=["new_product", "new_merchant", "new_category"])


def token_shares(stream, n_prompt, n_completion) -> pd.DataFrame:
    """Each stream's share of all tokens and of the loss tokens (the completions only)."""
    df = pd.DataFrame({"stream": stream, "prompt": n_prompt, "loss": n_completion})
    df["tokens"] = df["prompt"] + df["loss"]
    g = df.groupby("stream", sort=False)[["tokens", "loss"]].sum()
    return pd.DataFrame(
        {
            "share of tokens": g["tokens"] / g["tokens"].sum(),
            "share of loss": g["loss"] / g["loss"].sum(),
        }
    )


# ---- Sections 2 and 7: metrics


def one_dcg(grades, static, k: int = 10) -> float:
    """OneDCG@k: DCG of gains 100 (2^(r + s) - 1) / 15, divided by the DCG of k gains of 100.

    r is the judge's grade (0 to 3) and s a static quality score in [0, 1]. Unlike NDCG, the
    normalizer is a constant, so a list of 3 perfect products scores below a list of 10.
    """
    r = np.asarray(grades, float)[:k]
    s = np.asarray(static, float)[:k]
    discount = 1 / np.log2(np.arange(2, k + 2))
    gain = 100 * (2 ** (r + s) - 1) / 15
    return float((gain * discount[: len(gain)]).sum() / (100 * discount.sum()))


def pool_recall(candidates: dict[str, list], targets: list[set], leave_out: str | None = None):
    """Per user: share of held-out purchases found by the union of the candidate generators."""
    names = [n for n in candidates if n != leave_out]
    out = np.full(len(targets), np.nan)
    for u, t in enumerate(targets):
        if t:
            pool = set().union(*(set(np.asarray(candidates[n][u]).tolist()) for n in names))
            out[u] = len(t & pool) / len(t)
    return out


def incremental_pool_recall(candidates: dict[str, list], targets: list[set]) -> pd.DataFrame:
    """Drop in pool recall, in points, when one generator leaves the pool (Part 6, Section 7)."""
    full = pool_recall(candidates, targets)
    rows = []
    for name in candidates:
        alone = pool_recall({name: candidates[name]}, targets)
        drop = full - pool_recall(candidates, targets, leave_out=name)
        rows.append(
            {
                "generator": name,
                "recall alone": np.nanmean(alone),
                "incremental pool recall (points)": 100 * np.nanmean(drop),
            }
        )
    return pd.DataFrame(rows).assign(**{"pool recall": np.nanmean(full)})


# ---- Section 6: a small generator with autoregressive and multi-token heads


class Vocab:
    """Special tokens, words, actions, then one token per code at each level."""

    SPECIAL = ["<pad>", "<sep>", "<search>", "<rec>", "<catalog>", "<click>", "<cart>", "<buy>"]

    def __init__(self, words: Sequence[str], levels: int, n_codes: int):
        self.words = list(self.SPECIAL) + list(words)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.levels, self.n_codes = levels, n_codes
        self.code_base = len(self.words)
        self.size = self.code_base + levels * n_codes

    def __getitem__(self, w: str) -> int:
        return self.index[w]

    def sid_tokens(self, sid) -> list[int]:
        return [self.code_base + level * self.n_codes + int(c) for level, c in enumerate(sid)]

    def search(self, query: str) -> list[int]:
        return [self["<search>"], *(self[w] for w in query.split()), self["<sep>"]]

    def catalog(self, words: str) -> list[int]:
        return [self["<catalog>"], *(self[w] for w in words.split()), self["<sep>"]]

    def rec(self, sids, actions) -> list[int]:
        act = (self["<click>"], self["<cart>"], self["<buy>"])
        out = [self["<rec>"]]
        for s, a in zip(sids, actions):
            out += [act[int(a)], *self.sid_tokens(s)]
        return out + [self["<sep>"]]


@dataclass(frozen=True)
class SIDGeneratorConfig:
    dim: int = 64
    layers: int = 2
    heads: int = 4
    dropout: float = 0.1
    max_len: int = 112
    epochs: int = 4
    batch: int = 256
    lr: float = 3e-3
    seed: int = 0


class SIDNet(nn.Module):
    """Causal transformer. ``ar`` reads the code of level l at position p; ``mtp`` reads all
    levels at once from the last prompt position, with no code attending to another."""

    def __init__(self, vocab: Vocab, cfg: SIDGeneratorConfig):
        super().__init__()
        self.levels, self.n_codes = vocab.levels, vocab.n_codes
        self.token = nn.Embedding(vocab.size, cfg.dim, padding_idx=0)
        self.pos = nn.Embedding(cfg.max_len, cfg.dim)
        for e in (self.token, self.pos):
            nn.init.normal_(e.weight, std=0.02)
        self.blocks = nn.ModuleList(
            Block(cfg.dim, cfg.heads, cfg.dropout) for _ in range(cfg.layers)
        )
        self.norm = nn.LayerNorm(cfg.dim)
        self.ar = nn.Linear(cfg.dim, self.levels * self.n_codes)
        self.mtp = nn.Linear(cfg.dim, self.levels * self.n_codes)

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        h = self.token(x) + self.pos(torch.arange(x.shape[1]))
        for b in self.blocks:
            h = b(h)
        return self.norm(h)


class SIDGenerator:
    """Train on (prompt, SID) pairs; decode autoregressively or all codes at once."""

    def __init__(self, vocab: Vocab, config: SIDGeneratorConfig | None = None):
        self.vocab, self.cfg = vocab, config or SIDGeneratorConfig()

    def _pad(self, rows: list[list[int]]) -> torch.Tensor:
        t = max(map(len, rows))
        x = np.zeros((len(rows), t), np.int64)
        for r, row in enumerate(rows):
            x[r, : len(row)] = row
        return torch.as_tensor(x)

    def _clip(self, prompt: list[int]) -> list[int]:
        """Keep the task token and the newest events if the prompt is too long."""
        room = self.cfg.max_len - self.vocab.levels
        return prompt if len(prompt) <= room else [prompt[0], *prompt[len(prompt) - room + 1 :]]

    def fit(self, prompts: list[list[int]], sids: np.ndarray, mtp: bool = True) -> SIDGenerator:
        """Loss on the completion only: AR cross-entropy per code, plus the MTP heads."""
        cfg, v = self.cfg, self.vocab
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        self.net = SIDNet(v, cfg)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=0.01)
        n_batches = int(np.ceil(len(prompts) / cfg.batch))
        sched = warmup_and_decay(opt, cfg.lr, cfg.epochs * n_batches)
        prompts = [self._clip(p) for p in prompts]
        sids = np.asarray(sids)
        lv = torch.arange(v.levels)
        self.losses = []
        self.net.train()
        for _ in range(cfg.epochs):
            total = 0.0
            for part in np.array_split(rng.permutation(len(prompts)), n_batches):
                rows = [prompts[i] + v.sid_tokens(sids[i])[:-1] for i in part]
                x = self._pad(rows)
                h = self.net.hidden(x)
                end = torch.as_tensor([len(prompts[i]) - 1 for i in part])
                pos = end[:, None] + lv[None]  # position that predicts each level
                hh = h[torch.arange(len(part))[:, None], pos]  # batch x levels x dim
                logits = self.net.ar(hh).view(len(part), v.levels, v.levels, v.n_codes)
                logits = logits[:, lv, lv]  # level l read at position end + l
                y = torch.as_tensor(sids[part])
                loss = F.cross_entropy(logits.reshape(-1, v.n_codes), y.reshape(-1))
                if mtp:
                    m = self.net.mtp(h[torch.arange(len(part)), end]).view(-1, v.levels, v.n_codes)
                    loss = loss + F.cross_entropy(m.reshape(-1, v.n_codes), y.reshape(-1))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                total += loss.item()
            self.losses.append(total / n_batches)
        self.net.eval()
        return self

    @torch.no_grad()
    def decode_ar(self, prompt: list[int], index: SIDIndex, market: int, beam: int):
        """One code per step, so an ID costs one pass per level. Returns (sids, log_prob)."""
        v, prompt = self.vocab, self._clip(prompt)
        beams, score = [()], np.zeros(1)
        for level in range(v.levels):
            x = self._pad([prompt + v.sid_tokens(b) for b in beams])
            h = self.net.hidden(x)[:, len(prompt) - 1 + level]
            lp = F.log_softmax(self.net.ar(h).view(-1, v.levels, v.n_codes)[:, level], -1).numpy()
            cand, cs = [], []
            for b, prefix in enumerate(beams):
                ok = index.allowed(prefix, market)
                cand += [(*prefix, int(c)) for c in ok]
                cs.append(score[b] + lp[b, ok])
            cs = np.concatenate(cs) if cs else np.array([])
            top = np.argsort(-cs, kind="stable")[:beam]
            beams, score = [cand[i] for i in top], cs[top]
        return np.array(beams, int).reshape(-1, v.levels), score

    @torch.no_grad()
    def decode_mtp(self, prompt: list[int], index: SIDIndex, market: int, beam: int):
        """All code distributions from one pass, then a beam walk over valid prefixes."""
        v, prompt = self.vocab, self._clip(prompt)
        h = self.net.hidden(self._pad([prompt]))[0, len(prompt) - 1]
        lp = F.log_softmax(self.net.mtp(h).view(v.levels, v.n_codes), -1).numpy()
        beams, score = [()], np.zeros(1)
        for level in range(v.levels):
            cand, cs = [], []
            for b, prefix in enumerate(beams):
                ok = index.allowed(prefix, market)
                cand += [(*prefix, int(c)) for c in ok]
                cs.append(score[b] + lp[level, ok])
            cs = np.concatenate(cs) if cs else np.array([])
            top = np.argsort(-cs, kind="stable")[:beam]
            beams, score = [cand[i] for i in top], cs[top]
        return np.array(beams, int).reshape(-1, v.levels), score

    @torch.no_grad()
    def rescore(self, prompt: list[int], sids: np.ndarray) -> np.ndarray:
        """Joint log p(s | prompt) under the AR head, for all candidates in one batched pass.

        This plays the role of Shopify's 350M-parameter ranker, which is a separate model.
        """
        v, prompt = self.vocab, self._clip(prompt)
        if not len(sids):
            return np.array([])
        x = self._pad([prompt + v.sid_tokens(s)[:-1] for s in sids])
        lv = torch.arange(v.levels)
        h = self.net.hidden(x)[:, len(prompt) - 1 + lv]
        lp = F.log_softmax(self.net.ar(h).view(len(sids), v.levels, v.levels, v.n_codes), -1)
        lp = lp[:, lv, lv]
        y = torch.as_tensor(np.asarray(sids))
        return lp.gather(2, y[:, :, None]).squeeze(2).sum(1).numpy()
