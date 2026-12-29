"""End-to-end behavior of the trained models on a small Heron log."""

import copy

import numpy as np
import pytest
import torch

from evorec.benchmark import Popularity, cohort_table, evaluate, heron_eligibility
from evorec.cf import ItemKNN
from evorec.llm_ranker import LLMRanker, fit_catalog_head
from evorec.mf import BPRMF, ImplicitALS
from evorec.semantic_id import CodeTrie, GenerativeRetriever
from evorec.sequence import EventModel
from evorec.serving import evaluate_at_cache_age, make_queries
from evorec.two_tower import TwoTowerRecommender

MODELS = {
    "popularity": lambda: Popularity(),
    "item cf": lambda: ItemKNN(),
    "als": lambda: ImplicitALS(8),
    "bpr": lambda: BPRMF(8, n_epochs=5),
    "two-tower": lambda: TwoTowerRecommender(dim=16, epochs=2),
    "event": lambda: EventModel(dim=16, epochs=2),
    "event multi-token": lambda: EventModel(dim=16, epochs=2, half_life=12.0, out_dim=8),
    "semantic": lambda: GenerativeRetriever(dim=16, epochs=2, n_codes=8, n_beams=20),
    "llm": lambda: LLMRanker(dim=16, phase1_epochs=1, phase2_epochs=2, budget=60),
}


@pytest.fixture(scope="module")
def fitted(small_split):
    return {name: make().fit(small_split.train) for name, make in MODELS.items()}


@pytest.mark.parametrize("name", MODELS)
def test_contract(name, fitted, small_log, small_split):
    """Finite scores of the right shape, deterministic, and usable by the shared benchmark."""
    q = make_queries(small_split.train, np.arange(30), small_split.cutoff, small_split.end)
    s = fitted[name].score_queries(q)
    assert s.shape == (30, small_split.train.n_items) and np.isfinite(s).all()
    assert np.allclose(s, fitted[name].score_queries(q))
    eligible = heron_eligibility(small_log, 42 * 24)
    r = evaluate(name, fitted[name], small_split, eligible=eligible)
    assert 0 <= r.summary()["ndcg"] <= 1
    seen = small_split.seen_mask()
    for u, row in zip(r.per_user["user"], r.lists):
        row = row[row >= 0]
        assert not seen[u, row].any() and eligible[u, row].all()
    cells = cohort_table(r)
    assert cells["targets"].sum() == sum(map(len, small_split.targets().values()))


@pytest.mark.parametrize("name", ["item cf", "two-tower", "event", "semantic", "llm"])
def test_scores_ignore_events_after_the_request(name, fitted, small_data):
    """The same query built from the full log and from a truncated log gives the same scores."""
    t = 38 * 24.0
    users = np.arange(20)
    past = small_data.subset(small_data.ts < t)
    a = fitted[name].score_queries(make_queries(small_data, users, t))
    b = fitted[name].score_queries(make_queries(past, users, t))
    assert np.allclose(a, b, atol=1e-5)


def test_event_model_is_causal(small_split):
    """Changing a later token must not change the hidden state at an earlier position."""
    m = EventModel(dim=16, epochs=1).fit(small_split.train)
    hist = small_split.train.histories()
    u = [int(np.argmax([len(h) for h in hist]))]
    b = m._train_batch(small_split.train, hist, u, np.random.default_rng(0))
    m.net.eval()
    with torch.no_grad():
        before = m.net.hidden(b)
        b.item[0, 6] = (b.item[0, 6] + 1) % small_split.train.n_items
        b.outcome[0, 6] += 1
        after = m.net.hidden(b)
    assert torch.allclose(before[0, :6], after[0, :6], atol=1e-6)
    assert not torch.allclose(before[0, 6:], after[0, 6:], atol=1e-6)


def test_serving_position_matches_training_position(small_split):
    """score_queries must build the same input as training does for the same history."""
    t = small_split.train
    m = EventModel(dim=16, epochs=1, window=10_000).fit(t)
    m.net.eval()
    hist = t.histories()
    u = int(np.argmax([len(h) for h in hist]))
    rows = hist[u]
    b = m._train_batch(t, hist, [u], np.random.default_rng(0))
    j = len(rows) - 1
    b.device[0] = torch.as_tensor(t.device[rows])  # training hides some devices at random
    with torch.no_grad():
        h = m.net.hidden(b)[0, j][None]
        train_logits = m.net.catalog_logits(h, b.ts[0, j][None]).clamp(min=-1e6).numpy()
    q = make_queries(t, np.array([u]), t.ts[rows[j]], device=t.device[rows[[j]]], length=10_000)
    assert (q.rows >= 0).sum() == j
    assert np.allclose(m.score_queries(q), train_logits, atol=1e-4)


def test_unreleased_titles_are_not_a_choice(fitted, small_split):
    t = small_split.train
    now = 10 * 24.0
    q = make_queries(t, np.arange(10), now)
    s = fitted["event"].score_queries(q)
    later = t.items.release > now
    assert later.any()
    assert s[:, later].max() < s[:, ~later].min()


def test_new_titles_are_scored_from_metadata(fitted, small_split):
    q = make_queries(small_split.train, np.arange(10), small_split.cutoff, small_split.end)
    cold = np.flatnonzero(small_split.cold_items())
    for name in ("event", "llm", "two-tower"):
        assert np.ptp(fitted[name].score_queries(q)[:, cold], axis=1).min() > 1e-3


def test_warm_start_continues_from_old_weights(small_split):
    t = small_split.train
    old = EventModel(dim=16, epochs=4).fit(t.subset(t.ts < 28 * 24))
    cold = EventModel(dim=16, epochs=1).fit(t)
    warm = EventModel(dim=16, epochs=1).fit(t, warm_start=old)
    assert warm.losses[0] < cold.losses[0]


def test_free_beams_may_be_invalid_and_trie_beams_never(fitted, small_split):
    m = fitted["semantic"]
    q = make_queries(small_split.train, np.arange(20), small_split.cutoff)
    safe = m.generate(q.items, 10, CodeTrie(m.ids))
    assert (safe.item >= 0).all()
    assert (np.diff(safe.log_prob, axis=1) <= 1e-5).all()
    free = m.generate(q.items, 10)
    for codes, item in zip(free.codes.reshape(-1, m.ids.shape[1]), free.item.ravel()):
        assert item == -1 or np.array_equal(m.ids[item], codes)


def test_sharing_the_last_digit_keeps_the_prefix_probability(fitted, small_split):
    m = fitted["semantic"]
    trie = CodeTrie(m.ids)
    prefix = next(p for p in map(tuple, m.ids[m.unseen, :-1].tolist()) if len(trie.allowed(p)) > 1)
    digits = sorted(trie.allowed(prefix))
    logp = torch.full((1, m.lm.sizes[-1]), float("-inf"))
    logp[0, digits] = torch.log_softmax(torch.randn(len(digits)), 0)
    out = m._share_last_digit(logp, [prefix], trie)[0, digits].exp()
    assert out.sum().item() == pytest.approx(1)
    for d, p in zip(digits, out):
        if m.unseen[trie.leaf[(*prefix, d)]]:
            assert p.item() == pytest.approx(1 / len(digits))


def test_new_titles_need_the_shared_digit(small_split):
    """A trained model has never seen the last digit of a new title, so it all but excludes it."""
    m = GenerativeRetriever(dim=32, epochs=25, n_codes=8).fit(small_split.train)
    q = make_queries(small_split.train, np.arange(30), small_split.cutoff)
    plain = copy.copy(m)
    plain.share_last_digit = False
    trie, share = CodeTrie(m.ids), []
    for model in (m, plain):
        b = model.generate(q.items, 100, trie)
        new = np.where(b.item >= 0, m.unseen[b.item], False)
        share.append(float((np.exp(b.log_prob) * new).sum(1).mean()))
    assert share[0] > 2 * share[1], share


def test_beam_score_is_the_sequence_log_probability(fitted, small_split):
    m = fitted["semantic"]
    q = make_queries(small_split.train, np.array([0]), small_split.cutoff)
    b = m.generate(q.items, 5)
    row = q.items[0]
    hist = row[row >= 0][-(m.max_titles - 1) :]
    prompt = np.r_[m.lm.start, m.tokens[hist].ravel()].astype(int)
    code = b.codes[0, 0] + m.lm.offset[:-1]
    x = torch.as_tensor(np.r_[prompt, code[:-1]][None])
    with torch.no_grad():
        logp = torch.log_softmax(m._by_level(m.lm(x)), -1)[0, len(prompt) - 1 :]
    total = logp[torch.arange(len(code)), torch.as_tensor(code)].sum().item()
    assert total == pytest.approx(b.log_prob[0, 0], abs=1e-4)


def test_prompt_respects_the_budget(fitted, small_data):
    v = fitted["llm"].verbalizer
    q = make_queries(small_data, np.arange(40), 40 * 24.0)
    for budget in (10, 40, 160):
        for r in q.rows:
            words = v.prompt(small_data, r[r >= 0], 40 * 24.0, budget)
            assert len(words) <= budget and words[-1] == "<rank>"


def test_every_serving_position_occurs_in_training(small_data):
    """A learned position that training never visits is noise at serving time.

    The first version of LLMRanker failed here: full prompts ended at positions where no rank
    marker had ever been trained, and longer prompts then looked worse than short ones.
    """
    m = LLMRanker(budget=60)
    m._build_vocab(small_data.items)
    rng = np.random.default_rng(0)
    trained = set()
    for _ in range(20):
        for rows in small_data.histories():
            words, _ = m._training_text(small_data, rows, rng)
            trained |= {p for p, w in enumerate(words) if w == "<rank>"}
    q = make_queries(small_data, np.arange(small_data.n_users), 42 * 24.0)
    served = {len(m.verbalizer.prompt(small_data, r[r >= 0], 42 * 24.0, 60)) - 1 for r in q.rows}
    assert max(served) >= 58
    assert served <= trained


def test_cache_age_uses_older_history(fitted, small_data):
    fresh = evaluate_at_cache_age(fitted["item cf"], small_data, 35 * 24, 0)
    stale = evaluate_at_cache_age(fitted["item cf"], small_data, 35 * 24, 96)
    assert len(fresh["mrr"]) == len(stale["mrr"])
    assert not np.array_equal(fresh["mrr"], stale["mrr"])


def test_frozen_head_learns():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 5))
    y = (x @ rng.normal(size=(5, 4))).argmax(1)
    score = fit_catalog_head(x[:500], y[:500], 4)
    assert (score(x[500:]).argmax(1) == y[500:]).mean() > 0.85


def test_hf_backbone_with_a_random_tiny_model():
    """Checks the plumbing without a download. It says nothing about pretrained quality."""
    transformers = pytest.importorskip("transformers")
    from evorec.llm_ranker import HFBackbone

    class Tok:
        pad_token, eos_token = "0", "0"
        padding_side, truncation_side = "left", "right"

        def __call__(self, texts, **kw):
            assert self.padding_side == "right"
            assert self.truncation_side == "left"
            rows = [[1 + (ord(w[0]) % 30) for w in t.split()][-kw["max_length"] :] for t in texts]
            n = max(map(len, rows))
            ids = torch.tensor([r + [0] * (n - len(r)) for r in rows])
            mask = torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows])
            return transformers.BatchEncoding({"input_ids": ids, "attention_mask": mask})

    cfg = transformers.GPT2Config(vocab_size=32, n_embd=16, n_layer=1, n_head=2, n_positions=32)
    b = HFBackbone(transformers.GPT2Model(cfg), Tok())
    out = b.encode(["a b c", "a", "a b c d e"], batch=2)
    assert out.shape == (3, 16)
    # Padding must not change the vector of a short prompt.
    assert np.allclose(out[1], b.encode(["a"])[0], atol=1e-5)
    # A prompt that is too long loses its oldest words and keeps the request at the end.
    x, y = b.encode(["a b c d e f", "a b c d e g"], max_length=4)
    assert not np.allclose(x, y)
