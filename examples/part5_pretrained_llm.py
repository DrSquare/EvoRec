"""Part 5, Section 1 with a pretrained open-weight model (needs ``pip install transformers``).

    python examples/part5_pretrained_llm.py --model Qwen/Qwen2.5-0.5B --device cuda
    python examples/part5_pretrained_llm.py --model random      (a check without a download)

The backbone is frozen. It reads each prompt once, and only a softmax over the catalog is trained
on top. This is the cheapest test of whether the text carries a signal for your catalog. I have
run it only with ``--model random``, a tiny untrained network, so no pretrained result is claimed.
"""

from __future__ import annotations

import argparse

import numpy as np

from _common import END_DAY, SMALL, TEST_DAY, fresh_row, heron, heron_split, section, table
from evorec.benchmark import heron_eligibility
from evorec.cf import ContinueWatching, ItemKNN
from evorec.llm_ranker import HFBackbone, Verbalizer, fit_catalog_head
from evorec.serving import evaluate_at_cache_age, make_queries


class PretrainedRanker:
    def __init__(self, backbone: HFBackbone, items, words: int):
        self.backbone, self.verbalizer, self.words = backbone, Verbalizer(items), words

    def encode(self, q) -> np.ndarray:
        v = self.verbalizer
        prompts = [
            " ".join(v.prompt(q.data, r[r >= 0], t, self.words)[:-1])  # without the rank marker
            for r, t in zip(q.rows, q.as_of)
        ]
        return self.backbone.encode(prompts)

    def fit(self, train, n_examples: int, seed: int = 0) -> PretrainedRanker:
        rows = np.random.default_rng(seed).permutation(len(train))[:n_examples]
        x = self.encode(make_queries(train, train.user[rows], train.ts[rows], length=50))
        reward = np.where(train.finished[rows], 1.0, 0.3)
        self.head = fit_catalog_head(x, train.item[rows], train.n_items, reward)
        return self

    def score_queries(self, q) -> np.ndarray:
        return self.head(self.encode(q))


def random_backbone(items) -> HFBackbone:
    """An untrained two-layer GPT-2 with one token per word. It checks the plumbing only."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2Model, PreTrainedTokenizerFast

    v = Verbalizer(items)
    words = {w for i in range(len(items)) for w in v.title_sentence(i)}
    words |= set("mon tue wed thu fri sat sun night noon evening late same-day next-day".split())
    words |= set("days-later first-visit finished tried started same-series <rank>".split())
    vocab = {w: k for k, w in enumerate(["<unk>", "<pad>", *sorted(words)])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>")
    cfg = GPT2Config(vocab_size=len(vocab), n_embd=64, n_layer=2, n_head=2, n_positions=512)
    return HFBackbone(GPT2Model(cfg), fast)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", default="random", help="Hugging Face model ID, or 'random'")
    p.add_argument("--device", default="cpu")
    p.add_argument("--examples", type=int, default=20_000, help="training prompts")
    p.add_argument("--words", type=int, default=120, help="words per prompt")
    a = p.parse_args()

    log = heron()
    data, split = heron_split(log)
    eligible = heron_eligibility(log, END_DAY * 24)
    if a.model == "random":
        backbone = random_backbone(data.items)
    else:
        backbone = HFBackbone.from_pretrained(a.model, a.device)
    n = 200 if SMALL else a.examples
    ranker = PretrainedRanker(backbone, data.items, a.words).fit(split.train, n)
    rule = ContinueWatching(ItemKNN()).fit(split.train)
    fresh = {
        name: evaluate_at_cache_age(m, data, TEST_DAY * 24, 0.0, eligible)
        for name, m in (("rule", rule), (f"frozen {a.model} + trained head", ranker))
    }
    section("Fresh lists, next new title")
    print(table([{"model": n, **fresh_row(r, fresh["rule"])} for n, r in fresh.items()]))


if __name__ == "__main__":
    main()
