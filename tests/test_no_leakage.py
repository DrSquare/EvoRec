"""The future must not reach the inputs. These tests change the future and expect no effect."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from evorec.data import from_heron, point_in_time_mean, temporal_split
from evorec.data.splits import per_user_split
from evorec.ranking import FEATURES, build_rows
from evorec.serving import make_queries
from evorec.tokenization import RawEvent, merge_log, tokenize, training_steps
from evorec.two_tower import history_matrix


def test_point_in_time_mean_ignores_present_and_future():
    key = np.array([0, 0, 0, 1, 0])
    ts = np.array([1.0, 2.0, 2.0, 2.5, 3.0])
    value = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    out = point_in_time_mean(key, ts, ts, value, prior=0.5, strength=2)
    assert out[0] == out[3] == 0.5  # nothing earlier
    assert out[1] == out[2] == pytest.approx((1 + 1) / 3)  # same time: they do not see each other
    assert out[4] == pytest.approx((1 + 0 + 1 + 1) / 5)
    changed = value.copy()
    changed[4] = 99
    assert np.array_equal(out, point_in_time_mean(key, ts, ts, changed, 0.5, 2))


def test_point_in_time_mean_waits_for_the_outcome():
    """A film that runs from 8:00 to 9:47 pm says nothing at 9:00 pm."""
    key, ts, end = np.zeros(3, int), np.array([20.0, 21.0, 22.0]), np.array([21.8, 21.5, 23.0])
    out = point_in_time_mean(key, ts, end, np.array([1.0, 0.0, 1.0]), prior=0.5, strength=2)
    assert out[1] == 0.5
    assert out[2] == pytest.approx((1 + 0 + 1) / 4)


def test_training_step_has_no_current_outcome():
    ev = [RawEvent(t, name, "play", 60.0) for t, name in enumerate("ABC")]
    steps = training_steps(tokenize(ev))
    for t, s in enumerate(steps, start=1):
        assert len(s.history) == t
        assert s.label not in {tok.title for tok in s.history}
        assert not hasattr(s.request, "minutes")


def test_no_token_spans_the_cutoff():
    events = pd.DataFrame(
        dict(
            user_id=[0, 0],
            item_id=[0, 0],
            ts=[10.0, 30.0],
            type=["play", "play"],
            value=[22.0, 71.0],
            device=["tv", "tv"],
            source=["home", "home"],
            request_id=[1, 2],
        )
    )
    joined = merge_log(events, np.array([95.0]))
    split = merge_log(events, np.array([95.0]), break_at=[24.0])
    assert joined["minutes"].tolist() == [93.0] and joined["finished"].tolist() == [True]
    assert split["minutes"].tolist() == [22.0, 71.0]
    # The second token finishes the film, because the first 22 minutes still count.
    assert split["finished"].tolist() == [False, True]
    visits = merge_log(events, np.array([95.0]), within_request=True)
    assert visits["minutes"].tolist() == [22.0, 71.0]


def test_vectorized_merge_equals_the_readable_one(small_log):
    runtime = small_log.items["minutes"].to_numpy(float)
    fast = merge_log(small_log.events, runtime)
    names = {str(i): m for i, m in enumerate(runtime)}
    for u in range(20):
        e = small_log.events[small_log.events["user_id"] == u]
        slow = tokenize(
            [RawEvent(r.ts, str(r.item_id), r.type, r.value, r.device) for r in e.itertuples()],
            names,
        )
        mine = fast[fast["user_id"] == u]
        assert [int(t.title) for t in slow] == mine["item_id"].tolist()
        assert np.allclose([t.outcome.minutes for t in slow], mine["minutes"])
        assert [t.outcome.finished for t in slow] == mine["finished"].tolist()
        assert [t.outcome.sessions for t in slow] == mine["sessions"].tolist()


def test_temporal_split(small_split):
    s = small_split
    assert s.train.ts.max() < s.cutoff <= s.test.ts.min()
    seen = s.seen_mask()
    for u, items in s.targets().items():
        assert not seen[u, items].any()
        assert len(set(items.tolist())) == len(items)


def test_per_user_split_keeps_order(small_data):
    s = per_user_split(small_data, 0.2)
    last = np.full(s.train.n_users, -np.inf)
    np.maximum.at(last, s.train.user, s.train.ts)
    held = np.unique(s.test.user)
    assert (last[held] < s.as_of(held)).all()


def test_history_matrix_is_strictly_past(small_data):
    d = small_data
    h = history_matrix(d, 5)
    for rows in d.histories()[:30]:
        for pos, row in enumerate(rows):
            past = d.item[rows[max(0, pos - 5) : pos]]
            assert h[row][h[row] >= 0].tolist() == past.tolist()


def test_queries_only_contain_started_events(small_data):
    d = small_data
    users = np.arange(d.n_users)
    t = 20 * 24 + 19.0
    q = make_queries(d, users, t)
    r = q.rows[q.rows >= 0]
    assert (d.ts[r] < t).all()
    assert len(r) == (d.ts < t).sum()
    row, _ = np.nonzero(q.rows >= 0)
    assert (d.user[r] == users[row]).all()
    assert (d.end[q.rows[q.outcome_known]] <= t).all()


def resumed_requests(log) -> np.ndarray:
    """Requests in which a member goes back to the title of the previous request."""
    e = log.events[log.events["type"] == "play"].drop_duplicates("request_id")
    e = e.sort_values(["user_id", "ts"])
    same = (e["user_id"] == e["user_id"].shift()) & (e["item_id"] == e["item_id"].shift())
    return e["request_id"][same].to_numpy()


def test_ranking_features_do_not_see_the_future(small_log):
    """Remove everything after a request from the log. Its features must not change.

    The probe includes members who resume a title. A token that spans both visits would hide the
    first one, and "already played" would then say no exactly when the answer is yes.
    """
    r = small_log.requests
    home = r[r["surface"] == "home"].sort_values("ts")
    resumed = home[home["request_id"].isin(resumed_requests(small_log))]
    assert len(resumed) >= 5
    sim = np.zeros((len(small_log.users), len(small_log.items)))
    probe = pd.concat([resumed.iloc[:25], home.iloc[:: len(home) // 25]]).drop_duplicates()
    full = build_rows(small_log, home, sim).frame
    for _, one in probe.iterrows():
        cut = replace(small_log, events=small_log.events[small_log.events["ts"] <= one["ts"]])
        only = build_rows(cut, home[home["request_id"] == one["request_id"]], sim).frame
        mine = full[full["request_id"] == one["request_id"]]
        assert np.allclose(only[FEATURES].to_numpy(), mine[FEATURES].to_numpy())


def test_model_inputs_do_not_reveal_a_resume(small_log):
    """The same check for the queries that sequence models read."""
    d = from_heron(small_log)
    r = small_log.requests.set_index("request_id").loc[resumed_requests(small_log)[:25]]
    for user, ts in zip(r["user_id"], r["ts"]):
        cut = from_heron(replace(small_log, events=small_log.events[small_log.events["ts"] <= ts]))
        a, b = (make_queries(x, np.array([user]), ts) for x in (d, cut))
        assert np.array_equal(a.items, b.items)
        assert np.array_equal(a.outcome_known, b.outcome_known)
        assert a.outcome_known[0, -1]


def test_from_heron_is_sorted_and_split_ready(small_log):
    d = from_heron(small_log, break_at=[35 * 24])
    assert (np.diff(d.ts) >= 0).all()
    s = temporal_split(d, 35 * 24)
    # A play that started before the cutoff can end shortly after it, but never a day later.
    assert s.train.end.max() < s.cutoff + 6
