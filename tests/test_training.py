"""What the models are trained on: labels, weights, and nothing from the future.

Two data sets make mistakes visible. In the first one, titles are random, so any model that does
much better than chance has seen the label. In the second one, title i is always followed by title
i + 1, so a model whose labels are misaligned cannot learn it.
"""

from dataclasses import replace

import numpy as np
import pytest
import torch

from evorec.cold_start import PopularInContext, run_bandit
from evorec.llm_ranker import LLMRanker
from evorec.ranking import FEATURES, build_rows, fit_ranker, grouped_ndcg, predict
from evorec.semantic_id import GenerativeRetriever
from evorec.sequence import EventModel
from evorec.serving import make_queries
from evorec.two_tower import TwoTowerRecommender
from test_evaluation import plays, table

N_ITEMS = 24


def log_of(sequences, **columns):
    """One member per row. Events are 5 hours apart."""
    n, t = sequences.shape
    user = np.tile(np.arange(n), t)
    ts = np.repeat(np.arange(t) * 5.0, n)
    return plays(user, sequences.T.ravel(), ts, table(N_ITEMS), n, **columns)


@pytest.fixture(scope="module")
def noise():
    return log_of(np.random.default_rng(0).integers(0, N_ITEMS, (300, 12)))


@pytest.fixture(scope="module")
def cycle():
    start = np.random.default_rng(0).integers(0, N_ITEMS, (300, 1))
    return log_of((start + np.arange(12)[None]) % N_ITEMS)


def next_title_accuracy(model, seed=1) -> float:
    start = np.random.default_rng(seed).integers(0, N_ITEMS, 200)
    fresh = log_of((start[:, None] + np.arange(6)[None]) % N_ITEMS)
    s = model.score_queries(make_queries(fresh, np.arange(200), 30.0))
    return float((s.argmax(1) == (start + 6) % N_ITEMS).mean())


def test_random_titles_cannot_be_learned(noise):
    """A label among the inputs would push these losses far below the entropy of the data."""
    chance = np.log(N_ITEMS)
    event = EventModel(dim=32, epochs=8, genre_weight=0.0, dropout=0.0).fit(noise)
    assert event.losses[-1] > 0.9 * chance
    order = EventModel(
        dim=32, epochs=8, genre_weight=0.0, dropout=0.0, single_target=4, shuffle_history=True
    ).fit(noise)
    assert order.losses[-1] > 0.9 * chance
    llm = LLMRanker(dim=32, phase1_epochs=0, phase2_epochs=8, dropout=0.0).fit(noise)
    assert llm.phase2_loss[-1] > 0.9 * chance
    tower = TwoTowerRecommender(dim=32, epochs=8, batch=128, temperature=0.2).fit(noise)
    assert tower.losses[-1] > 0.9 * np.log(128)


def test_models_learn_a_fixed_order(cycle):
    assert next_title_accuracy(EventModel(dim=32, epochs=30).fit(cycle)) > 0.9
    ordered = EventModel(dim=32, epochs=10, single_target=6).fit(cycle)
    assert next_title_accuracy(ordered) > 0.9
    llm = LLMRanker(dim=32, phase1_epochs=0, phase2_epochs=40, dropout=0.0).fit(cycle)
    assert next_title_accuracy(llm) > 0.9
    codes = GenerativeRetriever(n_levels=2, n_codes=6, dim=32, epochs=60, n_beams=10).fit(cycle)
    assert next_title_accuracy(codes) > 0.9


def test_shuffled_history_needs_single_targets(cycle):
    with pytest.raises(ValueError, match="single_target"):
        EventModel(shuffle_history=True).fit(cycle)


def test_no_position_reads_its_own_label(cycle):
    """In the cycle data no title repeats within 12 steps, so any match would be a leak."""
    m = EventModel(dim=8, epochs=1, single_target=2, shuffle_history=True).fit(cycle)
    hist, rng = cycle.histories(), np.random.default_rng(0)
    b = m._train_batch(cycle, hist, np.arange(50), rng)
    for j in range(b.item.shape[1]):
        assert not (b.item[:, : j + 1] == b.target[:, [j]]).any()
    place = np.concatenate([np.full(300, t) for t in range(12)])
    b = m._single_batch(cycle, hist, np.arange(1800, 1900), place, rng)
    row, last = torch.nonzero(b.target >= 0, as_tuple=True)
    assert row.tolist() == list(range(100))
    assert not (b.item == b.target[row, last][:, None]).any()


def test_running_outcomes_are_hidden_in_training():
    d = log_of(np.arange(24).reshape(2, 12), hours=7.0)  # each play ends after the next one starts
    m = EventModel(dim=8, epochs=1).fit(d)
    b = m._train_batch(d, d.histories(), np.arange(2), np.random.default_rng(0))
    assert (b.outcome == 0).all()


def test_event_weights():
    minutes = np.tile([5.0, 120.0], 12)
    d = log_of(np.arange(24).reshape(2, 12), value=np.sort(minutes))
    on, off = (EventModel(dim=8, epochs=1, weight_events=w).fit(d) for w in (True, False))
    rows = np.array([[0, 23]])  # a 5-minute clip and a 2-hour film
    short, long = on._targets(d, rows)["value"][0].tolist()
    assert long / short == pytest.approx(np.log1p(120) / np.log1p(5))
    assert off._targets(d, rows)["value"][0].tolist() == [1, 1]


def test_genre_target_adds_to_the_loss(cycle):
    m = EventModel(dim=8, epochs=1, genre_weight=1.0).fit(cycle)
    b = m._train_batch(cycle, cycle.histories(), np.arange(20), np.random.default_rng(0))
    genre = torch.tensor(cycle.items.genre)
    with torch.no_grad():
        with_genre = m._loss(b, genre).item()
        m.cfg = type(m.cfg)(**{**m.cfg.__dict__, "genre_weight": 0.0})
        without = m._loss(b, genre).item()
    assert with_genre > without + 0.1


def test_reward_decides_what_the_llm_ranker_prefers():
    """Titles 0 to 11 are always finished, the others never. Only a reward can tell them apart."""
    rng = np.random.default_rng(0)
    seq = rng.integers(0, N_ITEMS, (300, 12))
    done = seq.T.ravel() < 12
    d = log_of(seq, finished=done)
    q = make_queries(d, np.arange(50), 70.0)
    gap = []
    for partial in (1.0, 0.05):
        m = LLMRanker(dim=16, phase1_epochs=0, phase2_epochs=8, reward_partial=partial).fit(d)
        s = m.score_queries(q)
        gap.append(s[:, :12].mean() - s[:, 12:].mean())
    assert abs(gap[0]) < 0.5
    assert gap[1] > 1.5


def test_log_q_turns_lift_into_probability():
    """Tastes are identical here, so lift is 1 for every title and only popularity differs.

    The logit of the corrected model must grow one for one with log popularity. Without the
    correction it must stay flat.
    """
    rng = np.random.default_rng(0)
    p = np.arange(1, N_ITEMS + 1) ** 2.0
    d = log_of(rng.choice(N_ITEMS, (600, 12), p=p / p.sum()))
    q = make_queries(d, np.arange(100), 70.0)
    slope = {}
    for how in ("count", None):
        kw = dict(dim=16, epochs=15, batch=256, temperature=0.3, copies="keep")
        m = TwoTowerRecommender(log_q=how, **kw).fit(d)
        slope[how] = np.polyfit(np.log(p), m.score_queries(q).mean(0) / 0.3, 1)[0]
    assert slope["count"] == pytest.approx(1, abs=0.3)
    assert abs(slope[None]) < 0.3


def test_titles_without_plays_share_one_id():
    """Part 3, Section 6: an untrained ID goes to a shared bucket, and its own vector is unused."""
    d = log_of(np.random.default_rng(0).integers(0, N_ITEMS - 3, (100, 8)))
    new = np.arange(N_ITEMS) >= N_ITEMS - 3
    by_id = TwoTowerRecommender(features="id", dim=16, epochs=1).fit(d).index
    assert np.allclose(by_id[new], by_id[new][0]) and by_id[~new].std(0).max() > 0.01
    hybrid = TwoTowerRecommender(features="hybrid", dim=16, epochs=1).fit(d).index
    assert hybrid[new].std(0).max() > 0.01  # the metadata still tells them apart


def test_uniform_negatives_push_down_titles_without_plays():
    """The last title is never played. In-batch negatives never contain it, and uniform ones do."""
    rng = np.random.default_rng(0)
    d = log_of(rng.integers(0, N_ITEMS - 1, (600, 12)))
    q = make_queries(d, np.arange(100), 70.0)

    def gap(data, uniform):
        kw = dict(features="id", dim=16, epochs=15, batch=256, temperature=0.3)
        s = TwoTowerRecommender(uniform=uniform, **kw).fit(data).score_queries(q)
        return s[:, :-1].mean() - s[:, -1].mean()

    assert gap(d, 64) > gap(d, 0) + 0.2
    # If the title comes out after the last play, nobody passed on it, and it is not a negative.
    release = d.items.release.copy()
    release[-1] = d.ts.max() + 1
    later = replace(d, items=replace(d.items, release=release))
    assert gap(later, 64) < gap(d, 64) - 0.2
    with pytest.raises(ValueError, match="uniform"):
        TwoTowerRecommender(uniform=64, log_q="stream")


def test_ranking_rows_and_ranker(small_log):
    r = small_log.requests
    sim = np.zeros((len(small_log.users), len(small_log.items)))
    train = build_rows(small_log, r[r["ts"] < 28 * 24], sim)
    test = build_rows(small_log, r[r["ts"] >= 28 * 24], sim)
    f = train.frame
    ev = small_log.events[small_log.events["type"] == "play"]
    watched = ev.groupby(["request_id", "item_id"])["value"].sum()
    clicked = f[f["label"] > 0]
    share = [
        watched.get((a, b), 0) / small_log.items["minutes"][b]
        for a, b in zip(clicked["request_id"], clicked["item_id"])
    ]
    assert np.array_equal(clicked["label"].to_numpy() == 2, np.array(share) >= 0.9)
    assert (f.groupby("request_id")["label"].agg(lambda y: (y > 0).sum()) <= 1).all()
    rng = np.random.default_rng(0)
    chance = np.nanmean(grouped_ndcg(test, rng.random(len(test.frame))))
    for objective in ("lambdarank", "binary"):
        m = fit_ranker(train, objective, n_estimators=50)
        assert np.nanmean(grouped_ndcg(test, predict(m, test.frame))) > chance + 0.1
        assert list(m.feature_name_) == FEATURES
    m = fit_ranker(train, with_position=True, n_estimators=50)
    moved = test.frame.assign(position=20)
    assert np.array_equal(predict(m, test.frame), predict(m, moved))


def test_popularity_in_context():
    items = [0] * 50 + [1] * 50
    d = plays([0] * 100, items, np.arange(100), table(3), device=[0] * 50 + [1] * 50)
    m = PopularInContext(strength=1.0).fit(d)
    assert m.scores_for(np.array([0, 1])).argmax(1).tolist() == [0, 1]


def test_thompson_finds_the_new_title():
    appeal, plays_, shows = np.array([0.10, 0.13]), np.array([100, 0]), np.array([1000, 0])
    g, t = (run_bandit(p, appeal, plays_, shows, 5000, 300) for p in ("greedy", "thompson"))
    assert t.found_best > 0.9 > g.found_best + 0.1
