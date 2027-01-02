"""The evaluation code decides every conclusion, so it is checked against numbers done by hand."""

import numpy as np
import pytest

from evorec.benchmark import cohort_table, evaluate, heron_eligibility
from evorec.cf import ContinueWatching
from evorec.data import Interactions, ItemTable, temporal_split
from evorec.metrics import intra_list_diversity
from evorec.serving import UNKNOWN_DEVICE, cluster_mean_ci, evaluate_at_cache_age, make_queries


def table(n: int, series=None, release=None) -> ItemTable:
    series = np.full(n, -1) if series is None else np.asarray(series)
    follow = np.full(n, -1)
    same = np.flatnonzero((series[1:] == series[:-1]) & (series[1:] >= 0))
    follow[same] = same + 1
    return ItemTable(
        title=np.array([f"Title{i}" for i in range(n)]),
        genre=np.arange(n) % 2,
        genre_names=["a", "b"],
        text=np.array([f"{'ab'[i % 2]} topic{i % 3} word{i}" for i in range(n)]),
        release=np.zeros(n) if release is None else np.asarray(release, float),
        series=series,
        next_episode=follow,
    )


def plays(user, item, ts, items: ItemTable, n_users=None, hours=1.0, **columns) -> Interactions:
    n = len(user)
    base = dict(
        value=np.full(n, 60.0),
        finished=np.ones(n, bool),
        device=np.zeros(n, int),
        autoplay=np.zeros(n, bool),
    )
    base.update({k: np.asarray(v) for k, v in columns.items()})
    ts = np.asarray(ts, float)
    return Interactions(
        user=np.asarray(user),
        item=np.asarray(item),
        ts=ts,
        end=ts + hours,
        n_users=n_users or max(user) + 1,
        items=items,
        **base,
    )


class Fixed:
    """Returns the same scores for everyone and remembers what it was asked."""

    def __init__(self, scores):
        self.s, self.asked = np.asarray(scores, float), []

    def score_queries(self, q):
        self.asked.append(q)
        return np.tile(self.s, (len(q), 1))


def test_evaluate_by_hand():
    # Member 0 has seen title 0 and later plays 2 and 4. Member 1 is new and later plays 1.
    # Title 4 has no play in training. Scores order the catalog 0, 1, 2, 3, 4.
    d = plays([0, 2, 2, 2, 0, 0, 1], [0, 1, 2, 3, 2, 4, 1], [1, 2, 3, 4, 20, 21, 22], table(5))
    r = evaluate("fixed", Fixed([5, 4, 3, 2, 1]), temporal_split(d, 10.0), k=2)
    a, b = (r.per_user.set_index("user").loc[u] for u in (0, 1))
    # Member 0 sees 1, 2 (title 0 is hidden). Title 2 is in slot 2, title 4 is ranked fourth.
    ideal = 1 + 1 / np.log2(3)
    assert a["ndcg"] == pytest.approx((1 / np.log2(3)) / ideal)
    assert a["recall"] == pytest.approx(1 / 2)
    assert a["mrr"] == pytest.approx(1 / 2)
    # Member 1 sees 0, 1.
    assert b["ndcg"] == pytest.approx(1 / np.log2(3))
    assert b["recall"] == 1 and b["mrr"] == pytest.approx(1 / 2)
    cells = cohort_table(r).set_index(["member", "title"])
    assert cells.loc[("existing", "existing"), ["targets", "recall"]].tolist() == [1, 1.0]
    assert cells.loc[("existing", "new"), ["targets", "recall"]].tolist() == [1, 0.0]
    assert cells.loc[("new", "existing"), ["targets", "recall"]].tolist() == [1, 1.0]


def test_evaluate_respects_eligibility():
    d = plays([0, 1, 0], [0, 1, 2], [1, 2, 20], table(4))
    ok = np.ones((2, 4), bool)
    ok[0, 1] = False
    free = evaluate("f", Fixed([4, 3, 2, 1]), temporal_split(d, 10.0), k=1)
    limited = evaluate("f", Fixed([4, 3, 2, 1]), temporal_split(d, 10.0), k=1, eligible=ok)
    assert free.per_user["recall"].tolist() == [0.0]
    assert limited.per_user["recall"].tolist() == [1.0]


def test_cache_age_asks_for_the_past_only():
    d = plays([0] * 5, [0, 1, 2, 3, 4], [0, 10, 20, 30, 40], table(6), device=[0, 1, 2, 0, 1])
    for age in (0.0, 5.0, 15.0):
        m = Fixed([6, 5, 4, 3, 2, 1])
        r = evaluate_at_cache_age(m, d, 20.0, age)
        q = m.asked[0]
        play = d.ts[r["play"]]
        assert np.array_equal(q.as_of, play - age)
        assert np.array_equal(q.shown_at, play)
        for j, rows in enumerate(q.rows):
            known = rows[rows >= 0]
            assert known.tolist() == np.flatnonzero(d.ts < play[j] - age).tolist()
        expect = d.device[r["play"]] if age == 0 else np.full(len(play), UNKNOWN_DEVICE)
        assert np.array_equal(q.device, expect)


def test_cache_age_by_hand():
    # Scores order the catalog 0 to 5. The plays after hour 20 are titles 2, 3, 4.
    d = plays([0] * 5, [0, 1, 2, 3, 4], [0, 10, 20, 30, 40], table(6))
    m = Fixed([6, 5, 4, 3, 2, 1])
    # Fresh: everything watched before is hidden, so each play is ranked first.
    assert evaluate_at_cache_age(m, d, 20.0, 0.0)["mrr"].tolist() == [1, 1, 1]
    # 15 hours old: at hour 5 only title 0 is hidden, so title 1 still takes slot 1, and so on.
    assert evaluate_at_cache_age(m, d, 20.0, 15.0)["mrr"].tolist() == [1 / 2, 1 / 2, 1 / 2]


def test_cache_age_leaves_out_autoplay_and_marks_next_episodes():
    items = table(5, series=[7, 7, 7, -1, -1])
    d = plays([0] * 5, [0, 1, 2, 3, 4], [0, 10, 20, 30, 40], items, autoplay=[0, 0, 1, 0, 0])
    d = Interactions(**{**d.__dict__, "autoplay": d.autoplay.astype(bool)})
    r = evaluate_at_cache_age(Fixed([5, 4, 3, 2, 1]), d, 5.0, 0.0)
    assert d.item[r["play"]].tolist() == [1, 3, 4]
    assert r["next_episode"].tolist() == [True, False, False]


def test_repeated_plays_are_not_new():
    d = plays([0] * 4, [0, 1, 0, 2], [0, 10, 20, 30], table(4))
    assert d.item[evaluate_at_cache_age(Fixed([4, 3, 2, 1]), d, 5.0, 0.0)["play"]].tolist() == [
        1,
        2,
    ]


def test_continue_watching_rule():
    items = table(5, series=[7, 7, 7, -1, -1])
    d = plays([0, 0, 1], [3, 0, 4], [0, 10, 11], items)
    m = ContinueWatching(Fixed([5, 4, 3, 2, 1]))
    m.next_episode = items.next_episode
    s = m.score_queries(make_queries(d, np.array([0, 1]), 20.0))
    assert s[0].argmax() == 1  # the episode after title 0
    assert np.argsort(-s[0]).tolist() == [1, 0, 2, 3, 4]
    assert s[1].tolist() == [5, 4, 3, 2, 1]  # title 4 has no series


def test_interval_resamples_members_not_plays():
    """Copying each member's plays 50 times adds rows but no information."""
    rng = np.random.default_rng(0)
    x, who = rng.normal(size=100), np.arange(100)
    _, lo, hi = cluster_mean_ci(x, who)
    _, lo50, hi50 = cluster_mean_ci(np.repeat(x, 50), np.repeat(who, 50))
    assert (hi50 - lo50) == pytest.approx(hi - lo, rel=1e-9)
    assert (hi - lo) == pytest.approx(3.92 * x.std() / 10, rel=0.15)


def test_a_running_play_is_known_but_its_outcome_is_not():
    d = plays([0, 0], [0, 1], [0, 10], table(3), hours=2.0)
    q = make_queries(d, np.array([0, 0]), np.array([11.0, 13.0]))
    assert (q.rows >= 0).sum(1).tolist() == [2, 2]
    assert q.outcome_known[:, -1].tolist() == [False, True]


def test_kids_profiles_never_get_mature_titles(small_log):
    ok = heron_eligibility(small_log, 42 * 24)
    kids = small_log.users["kids_profile"].to_numpy(bool)
    mature = small_log.items["mature"].to_numpy(bool)
    assert kids.any() and not ok[np.ix_(kids, mature)].any()
    assert ok[np.ix_(~kids, mature)].all()
    early = heron_eligibility(small_log, 10 * 24)
    assert not early[:, small_log.items["release_day"].to_numpy() >= 10].any()


def test_diversity_by_hand():
    v = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert intra_list_diversity([0, 1], v) == pytest.approx(1.0)
    assert intra_list_diversity([0, 2], v) == pytest.approx(0.0)
    assert intra_list_diversity([0, 1, 2], v) == pytest.approx(2 / 3)


# ---- candidate sets: the same catalog for every model, and no filler in a list


def test_fresh_lists_hide_titles_that_are_not_released_yet():
    """Titles 4 and 5 arrive at hour 25. A model that scores them highly must not lose for it."""
    items = table(6, release=[0, 0, 0, 0, 25, 25])
    d = plays([0, 0, 0], [0, 1, 2], [0, 20, 30], items)
    r = evaluate_at_cache_age(Fixed([1, 2, 3, 4, 9, 8]), d, 10.0, 0.0)
    # Hour 20: titles 3, 2, 1 are candidates, so title 1 is third. Hour 30: 4, 5, 3, 2.
    assert r["mrr"].tolist() == [1 / 3, 1 / 4]


def test_release_mask_makes_models_comparable(small_log, small_data):
    """Adding a mask inside a model must change nothing, because the evaluation applies it."""
    d, release = small_data, small_data.items.release
    base = np.random.default_rng(0).normal(size=d.n_items)

    class Masked(Fixed):
        def score_queries(self, q):
            return np.where(release[None] > q.shown_at[:, None], -1e6, super().score_queries(q))

    ok = heron_eligibility(small_log, 42 * 24)
    a, b = (evaluate_at_cache_age(m(base), d, 30 * 24, 0.0, ok) for m in (Fixed, Masked))
    assert np.array_equal(a["mrr"], b["mrr"]) and np.array_equal(a["recall@10"], b["recall@10"])


def test_batch_lists_hide_titles_released_after_the_window():
    items = table(4, release=[0, 0, 0, 99])
    d = plays([0, 1, 0], [0, 1, 1], [1, 2, 20], items)
    r = evaluate("f", Fixed([1, 2, 3, 9]), temporal_split(d, 10.0), k=4)
    assert r.lists.tolist() == [[2, 1, -1, -1]]
    assert r.per_user["mrr"].tolist() == [1 / 2]


def test_a_short_list_is_not_filled_with_hidden_titles():
    # Member 0 has seen titles 0 to 3, so only 4 and 5 are left for a list of 5.
    d = plays([0] * 5, [0, 1, 2, 3, 4], [1, 2, 3, 4, 20], table(6))
    r = evaluate("f", Fixed([6, 5, 4, 3, 2, 1]), temporal_split(d, 10.0), k=5)
    assert r.lists.tolist() == [[4, 5, -1, -1, -1]]
    assert r.per_user[["ndcg", "recall", "mrr"]].to_numpy().tolist() == [[1.0, 1.0, 1.0]]
    assert r.extra["coverage"] == pytest.approx(2 / 6)
    assert r.extra["diversity"] == pytest.approx(
        intra_list_diversity([4, 5], d.items.content_matrix)
    )


def test_a_hidden_target_is_a_miss():
    d = plays([0, 1, 0], [0, 1, 2], [1, 2, 20], table(4))
    ok = np.ones((2, 4), bool)
    ok[0, 2] = False
    r = evaluate("f", Fixed([1, 1, 1, 1]), temporal_split(d, 10.0), k=4, eligible=ok)
    assert r.per_user[["ndcg", "recall", "mrr"]].to_numpy().tolist() == [[0.0, 0.0, 0.0]]
    fresh = evaluate_at_cache_age(Fixed([1, 1, 1, 1]), d, 10.0, 0.0, ok)
    assert fresh["mrr"].tolist() == [0.0] and fresh["recall@10"].tolist() == [0.0]


def test_fresh_recall_follows_the_list_that_is_shown():
    """19 tied candidates, 10 places: the average rank is 10 for all, but only 10 are shown."""
    n = 19
    for target, shown in ((3, 1.0), (15, 0.0)):
        d = plays([1, 0], [0, target], [0, 20], table(n))
        r = evaluate_at_cache_age(Fixed(np.zeros(n)), d, 10.0, 0.0)
        assert r["mrr"].tolist() == [1 / 10]  # ties count half in the rank
        assert r["recall@10"].tolist() == [shown]


def test_a_cached_list_may_not_come_from_a_younger_model():
    """A model trained until hour 24 cannot have computed a list at hour 20."""
    d = plays([0] * 4, [0, 1, 2, 3], [0, 10, 30, 80], table(5))
    m = Fixed([5, 4, 3, 2, 1])
    with pytest.raises(ValueError, match="trained"):
        evaluate_at_cache_age(m, d, 24.0, 10.0, trained_until=24.0)
    r = evaluate_at_cache_age(m, d, 34.0, 10.0, trained_until=24.0)
    assert d.item[r["play"]].tolist() == [3]
    assert (m.asked[-1].as_of >= 24.0).all()
