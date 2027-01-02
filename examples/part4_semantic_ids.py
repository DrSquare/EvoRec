"""Part 4, Sections 5 and 7: Semantic IDs, generative retrieval, and a selection step.

python examples/part4_semantic_ids.py        (about 4 minutes)
"""

from __future__ import annotations

import copy

import numpy as np

from _common import END_DAY, SMALL, TEST_DAY, epochs, heron, heron_split, save, section, table
from evorec import toy
from evorec.benchmark import cohort_table, evaluate, heron_eligibility
from evorec.cf import ItemKNN
from evorec.metrics import bootstrap_ci
from evorec.semantic_id import CodeTrie, GenerativeRetriever, rerank_with_reward, shared_prefix
from evorec.serving import make_queries


def main() -> None:
    section("1. Similar titles share a prefix (illustrative values from the article)")
    a, d, b = (toy.SEMANTIC_IDS[k] for k in ("Mystery A", "Mystery D", "Docu B"))
    print(f"Mystery A {a} and Mystery D {d}: shared prefix {shared_prefix(a, d)}")
    print(f"Mystery A {a} and Docu B    {b}: shared prefix {shared_prefix(a, b)}")
    print(f"TIGER needs 4 x 256 = {4 * 256:,} code embeddings for any catalog size")

    log = heron()
    data, split = heron_split(log)
    eligible = heron_eligibility(log, END_DAY * 24)
    model = GenerativeRetriever(epochs=epochs(30), n_codes=32, n_beams=10 if SMALL else 50).fit(
        split.train
    )

    section("2. Codes learned from Heron metadata")
    err = model.quantizer.errors
    print("mean squared residual after each level: " + ", ".join(f"{x:.3f}" for x in err))
    sizes = model.lm.sizes
    print(
        f"code vocabulary: {' + '.join(map(str, sizes))} = {sum(sizes)} for {len(model.ids):,} titles"
    )
    lights = int(log.items.index[log.items["title"] == "Harbor Lights"][0])
    code = model.ids[lights]
    alike = [
        i for i in range(len(model.ids)) if i != lights and shared_prefix(code, model.ids[i]) >= 3
    ]
    print(f"Harbor Lights has code {tuple(code.tolist())}. Titles with the same first 3 codes:")
    print(table(log.items.loc[alike[:4], ["title", "genre", "topic", "release_day"]]))

    section("3. A new failure mode: codes that match no title")
    n_q = 50 if SMALL else 500
    users = np.array(sorted(split.targets()))[:n_q]
    q = make_queries(split.train, users, TEST_DAY * 24, END_DAY * 24)
    free = model.generate(q.items, n_beams=10)
    safe = model.generate(q.items, n_beams=10, trie=CodeTrie(model.ids))
    invalid = [(x.item < 0).mean() for x in (free, safe)]
    print(f"invalid IDs among the top 10, free beam search:       {invalid[0]:.2%}")
    print(f"invalid IDs among the top 10, limited to real codes:  {invalid[1]:.2%}")
    print("The rate depends on the catalog. Do not carry it over to 1,000,000 titles.")

    section("4. Accuracy, and what happens to new titles")
    cells, rows = [], []
    plain = copy.copy(model)
    plain.share_last_digit = False
    for name, m in (
        ("item-to-item", ItemKNN().fit(split.train)),
        ("generative retrieval, last digit as learned", plain),
        ("generative retrieval, last digit shared", model),
    ):
        res = evaluate(name, m, split, eligible=eligible)
        c = cohort_table(res)
        new = c[(c["member"] == "existing") & (c["title"] == "new")]["recall"]
        s = res.summary()
        rows.append(
            {
                "model": name,
                "NDCG@10": s["ndcg"],
                "95% interval": f"{s['ndcg_lo']:.3f} to {s['ndcg_hi']:.3f}",
                "Recall@10, new titles": float(new.iloc[0]) if len(new) else np.nan,
            }
        )
        cells.append(c)
    text = table(rows)
    print(text)
    print(
        "New titles share a prefix with older ones, and only the last digit is new to the model."
        "\nWithout special treatment, that one digit is enough to hide them."
    )

    section("5. Generate many, then select with a reward model (the OneRec step)")
    # Reward: the smoothed finish rate of each title in training, plus half of the log-likelihood.
    t = split.train
    prior = t.finished.mean()
    title = (np.bincount(t.item, t.finished, t.n_items) + 5 * prior) / (t.popularity() + 5)
    wide = model.generate(q.items, n_beams=10 if SMALL else 50, trie=CodeTrie(model.ids))
    known = [set(t.item[t.user == u].tolist()) for u in users]

    def reward(k: int, items: np.ndarray) -> np.ndarray:
        unseen = np.array([i not in known[k] for i in items])
        likely = wide.log_prob[k][wide.item[k] >= 0]
        return np.where(unseen, np.log(title[items]) + 0.5 * likely, -np.inf)

    def likelihood(k: int, items: np.ndarray) -> np.ndarray:
        unseen = np.array([i not in known[k] for i in items])
        return np.where(unseen, wide.log_prob[k][wide.item[k] >= 0], -np.inf)

    later = split.targets()
    done = {(u, i) for u, i, f in zip(split.test.user, split.test.item, split.test.finished) if f}
    out, per_member = [], {}
    for name, rule in (("likelihood only", likelihood), ("reward model", reward)):
        lists = rerank_with_reward(wide, rule, 5)
        watched = np.array([np.mean([i in later[u] for i in row]) for u, row in zip(users, lists)])
        finished = np.array(
            [np.mean([(u, i) in done for i in row]) for u, row in zip(users, lists)]
        )
        per_member[name] = finished
        out.append({"top 5 chosen by": name, "played": watched.mean(), "finished": finished.mean()})
    print(table(out))
    gain = per_member["reward model"] - per_member["likelihood only"]
    lo, hi = bootstrap_ci(gain)
    print(
        f"finished, reward minus likelihood: {gain.mean():+.3f} (95% interval {lo:+.3f} to {hi:+.3f})"
    )
    print("The reward decides what the list optimizes, so it deserves as much care as the model.")
    save(
        "part4_semantic_ids.md",
        "# Part 4: generative retrieval on the Heron test week\n\n"
        + text
        + f"\n\nInvalid IDs in the top 10: {invalid[0]:.2%} with free beam search, "
        + f"{invalid[1]:.2%} when limited to real codes.\n\n"
        + table(out),
    )


if __name__ == "__main__":
    main()
