"""Part 6: one generative model for search and recommendation, on a simulated marketplace.

python examples/part6_generative_discovery.py        (about 40 minutes)

The marketplace has near-duplicate listings from many merchants, three markets, and search and
browsing sessions by the same buyers. Training uses days 0 to 34, and the test week is days 35
to 41. One world is simulated by default; pass --worlds 3 to repeat the comparisons.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from _common import SMALL, epochs, save, section, table
from evorec import toy
from evorec.data.market import (
    ATTRIBUTES,
    CATEGORY_NAMES,
    TYPE_NAMES,
    MarketConfig,
    judge_grade,
    simulate_market,
)
from evorec.serving import cluster_mean_ci
from evorec.sid_llm import (
    SIDGenerator,
    SIDGeneratorConfig,
    SIDIndex,
    Vocab,
    add_counter,
    compress_history,
    discovery_flags,
    id_purity,
    incremental_pool_recall,
    one_dcg,
    resnik_bits,
    resolve_joint,
    resolve_top_quality,
    rq_kmeans,
    token_shares,
    uniqueness,
)

TEST_HOUR = 35 * 24
N_CODES = 32
HISTORY = 20  # events in a recommendation prompt
K_SEARCH, K_REC = 10, 50


def ci(values, cluster, sign=False) -> str:
    m, lo, hi = cluster_mean_ci(np.asarray(values, float), np.asarray(cluster))
    f = "+.3f" if sign else ".3f"
    return f"{m:{f}} ({lo:{f}} to {hi:{f}})"


class World:
    """One simulated marketplace with its train and test periods."""

    def __init__(self, seed: int):
        size = dict(n_concepts=150, n_buyers=300, n_merchants=40) if SMALL else {}
        self.log = simulate_market(MarketConfig(seed=seed, **size))
        p, e = self.log.products, self.log.events
        self.train, self.test = e[e["ts"] < TEST_HOUR], e[e["ts"] >= TEST_HOUR]
        self.quality = p["quality"].to_numpy()
        self.market = self.log.buyers["market"].to_numpy()
        n = len(p)
        self.popularity = 1 + np.bincount(self.train["product"], minlength=n)
        self.flags = discovery_flags(e, p)
        self.words = ATTRIBUTES + TYPE_NAMES + CATEGORY_NAMES

    # ---- prompts and completions

    def by_buyer(self, events: pd.DataFrame) -> dict[int, tuple[np.ndarray, ...]]:
        """Per buyer: times, products, actions, and row labels, as arrays in time order."""
        out = {}
        for b, idx in events.groupby("buyer").indices.items():
            e = events.iloc[idx]
            out[int(b)] = (
                e["ts"].to_numpy(),
                e["product"].to_numpy(),
                e["action"].to_numpy(),
                e.index,
            )
        return out

    @staticmethod
    def history(ts, act, end: int, now: float, compress: bool) -> np.ndarray:
        """Positions of the events before ``end`` that go into the prompt, newest last."""
        idx = np.arange(end)
        if compress:
            idx = idx[compress_history((now - ts[:end]) / 24, act[:end])]
        return idx[-HISTORY:]

    def examples(self, codes, vocab: Vocab, compress=True, discovery=True, rec=True):
        """(stream, prompt, product) for the catalog, search, recommendation, discovery mixes."""
        out = []
        for prod, title in enumerate(self.log.products["title"]):
            a, b, t = title.split()
            for words in (title, f"{a} {t}", f"{b} {t}"):
                out.append(("catalog", vocab.catalog(words), prod))
        s, tr = self.log.searches, self.train
        q = tr[tr["search"] >= 0]
        for qid, prods in q.groupby("search")["product"]:
            for prod in prods.unique():
                out.append(("search", vocab.search(s["query"].iloc[qid]), int(prod)))
        if not rec:
            return out
        flags = self.flags.to_numpy()
        for ts, prods, act, rows in self.by_buyer(tr).values():
            for j in range(1, len(ts)):
                h = self.history(ts, act, j, ts[j], compress)
                prompt = vocab.rec(codes[prods[h]], act[h])
                out.append(("recommendation", prompt, int(prods[j])))
                if discovery:
                    for k, name in enumerate(self.flags.columns):
                        if flags[rows[j], k]:
                            out.append((f"discovery: {name}", prompt, int(prods[j])))
        return out

    # ---- evaluation

    def search_queries(self, n: int, seed: int = 0):
        """Test-week search sessions that ended in a purchase."""
        s, te = self.log.searches, self.test
        bought = te[(te["search"] >= 0) & (te["action"] == 2)]
        qids = bought["search"].unique()
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(qids, min(n, len(qids)), replace=False)), bought, s

    def eval_search(self, gen, index, vocab, decode: str, beam: int, n: int):
        qids, bought, s = self.search_queries(n)
        concept = self.log.products["concept"].to_numpy()
        dcg, rec, ms = [], [], []
        for qid in qids:
            query, buyer = s["query"].iloc[qid], int(s["buyer"].iloc[qid])
            mk, prompt = int(self.market[buyer]), vocab.search(query)
            t0 = time.perf_counter()
            if decode == "ar":
                sids, _ = gen.decode_ar(prompt, index, mk, beam)
            else:
                sids, lp = gen.decode_mtp(prompt, index, mk, beam)
                if decode == "mtp+rescore":
                    sids = sids[np.argsort(-gen.rescore(prompt, sids), kind="stable")]
            got = resolve_top_quality(sids, index, mk, self.quality, K_SEARCH)
            ms.append(1000 * (time.perf_counter() - t0))
            dcg.append(one_dcg(judge_grade(self.log, query, got), self.quality[got], K_SEARCH))
            want = set(concept[bought.loc[bought["search"] == qid, "product"]].tolist())
            rec.append(len(want & set(concept[got].tolist())) / len(want))
        return np.array(dcg), np.array(rec), np.array(ms), qids

    def rec_targets(self, n: int, seed: int = 0):
        te = self.test[self.test["action"] == 2]
        buyers = np.sort(te["buyer"].unique())
        buyers = np.sort(np.random.default_rng(seed).choice(buyers, min(n, len(buyers)), False))
        seen = self.train.groupby("buyer")["product"].agg(set)
        targets, new = [], []
        for b in buyers:
            t = set(te.loc[te["buyer"] == b, "product"].tolist())
            targets.append(t)
            new.append(t - seen.get(b, set()))
        return buyers, targets, new

    def rec_prompts(self, buyers, codes, vocab, compress=True):
        by = self.by_buyer(self.train)
        empty = (np.array([]), np.array([], int), np.array([], int), None)
        out = []
        for b in buyers:
            ts, prods, act, _ = by.get(int(b), empty)
            h = self.history(ts, act, len(ts), TEST_HOUR, compress)
            out.append(vocab.rec(codes[prods[h]], act[h]))
        return out

    def rec_lists(self, gen, index, prompts, buyers, rule: str, beam: int):
        lists = []
        for prompt, b in zip(prompts, buyers):
            mk = int(self.market[b])
            sids, lp = gen.decode_ar(prompt, index, mk, beam)
            if rule == "joint":
                lists.append(resolve_joint(sids, lp, index, mk, self.popularity, K_REC))
            else:
                lists.append(resolve_top_quality(sids, index, mk, self.popularity, K_REC))
        return lists


def recall(lists, targets) -> np.ndarray:
    return np.array(
        [len(t & set(x.tolist())) / len(t) if t else np.nan for x, t in zip(lists, targets)]
    )


def train(world, codes, examples, levels, n_codes, n_epochs):
    vocab = Vocab(world.words, levels, n_codes)
    prompts = [p for _, p, _ in examples]
    sids = codes[[i for _, _, i in examples]]
    cfg = SIDGeneratorConfig(epochs=epochs(n_epochs), seed=0)
    return SIDGenerator(vocab, cfg).fit(prompts, sids)


def main(n_worlds: int) -> None:
    n_q = 60 if SMALL else 400
    n_b = 60 if SMALL else 500
    report = ["# Part 6: one generative model for search and recommendation (simulated)\n"]

    section("1. Toby's history after compression (Section 4 of the article)")
    code = {"click": 0, "cart": 1, "purchase": 2}
    keep = compress_history(
        [days for _, _, days in toy.TOBY_SHOPPING], [code[a] for _, a, _ in toy.TOBY_SHOPPING]
    )
    for (name, action, days), k in zip(toy.TOBY_SHOPPING, keep):
        print(f"{name:22s}{action:10s}{days:4d} days ago   {'kept' if k else 'dropped'}")

    section("2. From IDs to products, by hand (Section 3 and Figure 3)")
    scores = {
        f"ID {sid}, product {j + 1}": p * s
        for sid, (p, shares) in toy.BOOT_IDS.items()
        for j, s in enumerate(shares)
    }
    for k, v in sorted(scores.items(), key=lambda kv: -kv[1]):
        print(f"{k}: {v:.2f}")
    print("One product per ID keeps 2 products. The joint rule keeps all 4, in this order.")

    rows_tok, rows_res, rows_mix, rows_dec, pools = [], [], [], [], []
    for w in range(n_worlds):
        world = World(seed=11 + w)
        log = world.log
        print(
            f"\nworld {w}: {len(log.products):,} listings of {log.products['concept'].nunique()} "
            f"products, {len(log.events):,} events, {len(log.searches):,} searches"
        )
        shared = rq_kmeans(log.embeddings, 3, N_CODES, seed=w)
        index = SIDIndex(shared, log.sold_in)

        section(f"3. Shared IDs versus unique IDs (world {w})")
        q = world.train[(world.train["search"] >= 0) & (world.train["action"] == 2)]
        qtext = log.searches["query"].to_numpy()[q["search"]]
        groups = list(pd.Series(q["product"].to_numpy()).groupby(qtext).agg(list))
        concept = log.products["concept"].to_numpy()
        tokenizers = (
            ("RQ-KMeans, 3 x 16", rq_kmeans(log.embeddings, 3, 16, seed=w)),
            ("RQ-KMeans, 3 x 32", shared),
            ("RQ-KMeans, 3 x 32, plus a counter digit", add_counter(shared)),
        )
        for name, codes in tokenizers:
            n_codes = max(N_CODES, int(codes.max()) + 1)
            ex = world.examples(codes, Vocab(world.words, codes.shape[1], n_codes), rec=False)
            gen = train(world, codes, ex, codes.shape[1], n_codes, 8)
            idx = SIDIndex(codes, log.sold_in)
            dcg, rec, _, qids = world.eval_search(gen, idx, gen.vocab, "ar", 20, n_q)
            purity = id_purity(codes, concept)
            rows_tok.append(
                {
                    "world": w,
                    "tokenizer": name,
                    "unique IDs": f"{uniqueness(codes):.1%}",
                    "listings that share an ID with another product": f"{purity['merged']:.1%}",
                    "products split across IDs": f"{purity['split']:.1%}",
                    "shared-prefix bits": resnik_bits(codes, groups),
                    "OneDCG@10": ci(dcg, qids),
                    "purchase Recall@10": rec.mean(),
                }
            )
        print(table(rows_tok[-len(tokenizers) :]))

        section(f"4. From IDs to products, and the training mix (world {w})")
        vocab = Vocab(world.words, 3, N_CODES)
        t0 = time.perf_counter()
        ex = world.examples(shared, vocab, compress=True, discovery=True)
        streams = pd.Series([name for name, _, _ in ex]).value_counts()
        for name in world.flags.columns:
            n_stream = int(streams.get(f"discovery: {name}", 0))
            assert n_stream > 0, f"the discovery stream {name} has no examples"
        print(streams.to_string())
        main_gen = train(world, shared, ex, 3, N_CODES, 4)
        ex_raw = world.examples(shared, vocab, compress=False, discovery=False)
        raw_gen = train(world, shared, ex_raw, 3, N_CODES, 4)
        print(f"two models trained in {time.perf_counter() - t0:.0f} s")
        shares = token_shares(
            [s.split(":")[0] for s, _, _ in ex], [len(p) for _, p, _ in ex], [3] * len(ex)
        )
        print(table(shares.reset_index()))

        buyers, targets, new = world.rec_targets(n_b)
        prompts = world.rec_prompts(buyers, shared, vocab, compress=True)
        joint = world.rec_lists(main_gen, index, prompts, buyers, "joint", K_REC)
        single = world.rec_lists(main_gen, index, prompts, buyers, "one per ID", K_REC)
        r_joint, r_single = recall(joint, targets), recall(single, targets)
        rows_res.append(
            {
                "world": w,
                "one product per ID": np.nanmean(r_single),
                "joint probability": np.nanmean(r_joint),
                "difference": ci(r_joint - r_single, buyers, sign=True),
            }
        )
        print(table(rows_res[-1:]))

        raw_prompts = world.rec_prompts(buyers, shared, vocab, compress=False)
        raw = world.rec_lists(raw_gen, index, raw_prompts, buyers, "joint", K_REC)
        has_new = np.array([bool(t) for t in new])
        d_main, d_raw = recall(joint, new), recall(raw, new)
        r_raw = recall(raw, targets)
        rows_mix.append(
            {
                "world": w,
                "Recall@50, raw histories": np.nanmean(r_raw),
                "Recall@50, compressed + discovery": np.nanmean(r_joint),
                "discovery Recall@50, raw": np.nanmean(d_raw),
                "discovery Recall@50, compressed + discovery": np.nanmean(d_main),
                "discovery difference": ci((d_main - d_raw)[has_new], buyers[has_new], sign=True),
            }
        )
        print(table(rows_mix[-1:]))

        section(f"5. Autoregressive versus multi-token decoding, search (world {w})")
        arms = (
            ("autoregressive", "ar", 20),
            ("multi-token", "mtp", 20),
            ("multi-token, wider beam", "mtp", 50),
            ("multi-token + re-scoring", "mtp+rescore", 50),
        )
        base = None
        for name, decode, beam in arms:
            dcg, rec, ms, qids = world.eval_search(main_gen, index, vocab, decode, beam, n_q)
            base = dcg if base is None else base
            rows_dec.append(
                {
                    "world": w,
                    "arm": name,
                    "beam": beam,
                    "passes": {"ar": 3, "mtp": 1, "mtp+rescore": 2}[decode],
                    "OneDCG@10": dcg.mean(),
                    "vs autoregressive": "" if dcg is base else ci(dcg - base, qids, sign=True),
                    "purchase Recall@10": rec.mean(),
                    "median ms (CPU)": np.median(ms),
                }
            )
        print(table(rows_dec[-len(arms) :]))

        section(f"6. Incremental pool recall (world {w})")
        tr = world.train
        cand: dict[str, list] = {"SID generator": joint}
        recent, co, pop = [], [], []
        by = dict(tuple(tr.groupby("buyer")))
        sess = tr.groupby(["buyer", "session"])["product"].agg(lambda x: sorted(set(x)))
        n = len(log.products)
        cooc = np.zeros((n, n), np.float32)
        for items in sess:
            for i in items:
                cooc[i, items] += 1
        np.fill_diagonal(cooc, 0)
        for b in buyers:
            mk = int(world.market[b])
            ok = log.sold_in[:, mk]
            h = by.get(b, tr.iloc[:0])["product"].to_numpy()[::-1]
            r = pd.unique(h)
            recent.append(r[ok[r]][:K_REC])
            s = cooc[h[:HISTORY]].sum(0) if len(h) else np.zeros(n)
            s = np.where(ok, s, -1)
            co.append(np.argsort(-s, kind="stable")[:K_REC])
            pop.append(np.argsort(-np.where(ok, world.popularity, -1), kind="stable")[:K_REC])
        cand.update({"recent engagement": recent, "item-to-item": co, "popular in market": pop})
        pool = incremental_pool_recall(cand, targets).assign(world=w)
        pools.append(pool)
        print(table(pool))

    report += [
        "## Shared IDs versus unique IDs (search only, AR decoding)\n",
        table(rows_tok),
        "\n## One product per ID versus joint probability (recommendation Recall@50)\n",
        table(rows_res),
        "\n## Raw histories versus compression plus discovery streams\n",
        table(rows_mix),
        "\n## Decoding (search)\n",
        table(rows_dec),
        "\n## Incremental pool recall, 50 candidates per generator\n",
        table(pd.concat(pools)),
    ]
    save("part6_generative_discovery.md", "\n".join(report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=1)
    main(ap.parse_args().worlds)
