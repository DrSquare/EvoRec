"""Part 5, Section 1: verbalize, read once, score the catalog.

    python examples/part5_llm_ranker.py        (about 14 minutes; four small models are trained)

The backbone is a transformer with about 0.1M parameters that has never read anything but Heron
logs. Please read the results as a check of the pipeline, and not as evidence about LLMs. For a pretrained backbone, see
part5_pretrained_llm.py.
"""

from __future__ import annotations

import time

import numpy as np

from _common import END_DAY, TEST_DAY, epochs, fresh_row, heron, heron_split, save, section, table
from evorec.benchmark import heron_eligibility
from evorec.llm_ranker import LLMRanker
from evorec.serving import evaluate_at_cache_age, make_queries


class WithBudget:
    """The same trained ranker, with a shorter prompt at serving time."""

    def __init__(self, model: LLMRanker, budget: int):
        self.model, self.budget = model, budget

    def score_queries(self, q):
        return self.model.score_queries(q, self.budget)


def main() -> None:
    log = heron()
    data, split = heron_split(log)
    eligible = heron_eligibility(log, END_DAY * 24)
    start = TEST_DAY * 24

    def measure(model):
        return fresh_row(evaluate_at_cache_age(model, data, start, 0.0, eligible))

    section("1. Two phases, and how many labels Phase 2 needs")
    rows, kept = [], None
    for share in (1.0, 0.1):
        for phase1 in (4, 0):
            m = LLMRanker(
                phase1_epochs=epochs(phase1) if phase1 else 0,
                phase2_epochs=epochs(24 if share == 1.0 else 96),
                label_share=share,
            ).fit(split.train)
            kept = kept or m
            rows.append(
                {
                    "Phase 1 (Heron text)": "yes" if phase1 else "no",
                    "members with Phase 2 labels": f"{share:.0%}",
                    **measure(m),
                }
            )
            print("  done:", rows[-1], flush=True)
    text = table(rows)
    print(text)

    section("2. What the model reads for Toby on Saturday at 8 pm")
    saturday = (TEST_DAY + 5) * 24 + 20.0
    q = make_queries(data, np.array([0]), saturday)
    known = q.rows[0][q.rows[0] >= 0]
    prompt = kept.verbalizer.prompt(data, known, saturday, 80)
    print(" ".join(prompt).replace("<rank> ", "<rank>\n"))
    s = kept.score_queries(q)[0]
    s[data.item[known]] = -np.inf
    s[~eligible[0]] = -np.inf
    top = np.argsort(-s)[:5]
    print("\nTop five for Toby:")
    print(table(log.items.loc[top, ["title", "genre", "topic", "format"]]))
    lights = int(log.items.index[log.items["title"] == "Harbor Lights"][0])
    print(
        f"Harbor Lights, a film without a play in training, is number {(s > s[lights]).sum() + 1}."
    )
    print(
        f"Output shape: {s.shape[0]:,} scores for {data.n_items:,} titles, so no title can be invented."
    )

    section("3. A shorter prompt")
    budgets = []
    probe = make_queries(data, np.arange(min(200, data.n_users)), start)
    for budget in (160, 80, 40, 20):
        m = WithBudget(kept, budget)
        m.score_queries(probe)
        t = time.perf_counter()
        for _ in range(3):
            m.score_queries(probe)
        ms = (time.perf_counter() - t) / 3 / len(probe) * 1000
        budgets.append({"words in prompt": budget, **measure(m), "ms per member": ms})
    print(table(budgets))
    save(
        "part5_llm_ranker.md",
        "# Part 5: LLM-style ranker on the Heron test week (fresh lists)\n\n"
        + text
        + "\n\n## Prompt length at serving time\n\n"
        + table(budgets),
    )


if __name__ == "__main__":
    main()
