"""Ranking inside a request group, with features rebuilt as of request time (Part 3, Section 5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data.heron import DEVICES, FORMATS, HeronLog
from .metrics import graded_ndcg_at_k

FEATURES = [
    "similarity",  # two-tower dot product, from a model trained on an earlier period
    "popularity_7d",
    "title_finish_rate",
    "genre_share",
    "days_since_genre",
    "is_next_episode",
    "already_played",
    "format",
    "device",
    "minutes",
    "weekend",
]


@dataclass(frozen=True)
class RankingRows:
    """Rows sorted by request. ``group`` holds the number of rows in each request."""

    frame: pd.DataFrame
    group: np.ndarray

    @property
    def x(self) -> pd.DataFrame:
        return self.frame[FEATURES]

    @property
    def y(self) -> np.ndarray:
        return self.frame["label"].to_numpy()


def build_rows(log: HeronLog, requests: pd.DataFrame, similarity: np.ndarray) -> RankingRows:
    """One row per impression. Label: 0 not played, 1 played, 2 finished.

    Every feature uses only plays that had ended before the request arrived. ``similarity``
    (members x titles) must come from a retriever that was trained before the first request here.
    If it has seen these plays, it has seen the labels.
    """
    it = log.items
    genre = pd.factorize(it["genre"])[0]
    fmt = it["format"].map(FORMATS.index).to_numpy()
    minutes = it["minutes"].to_numpy(float)
    series, episode = it["series_id"].to_numpy(), it["episode"].to_numpy()
    previous = np.full(len(it), -1)
    previous[1:][(series[1:] == series[:-1]) & (series[1:] >= 0)] = np.flatnonzero(
        (series[1:] == series[:-1]) & (series[1:] >= 0)
    )
    assert (episode[previous >= 0] > 0).all()

    # State is updated by single plays, each at the moment it ends. Merged tokens would leak: a
    # token that continues after the request has not ended yet, so the part that the member has
    # already watched would vanish exactly when the member is about to resume the title.
    ev = log.events[log.events["type"] == "play"]
    sitting = ~ev.duplicated(["request_id", "item_id"]).to_numpy()  # first play of each sitting
    t_end = ev["ts"].to_numpy() + ev["value"].to_numpy() / 60
    order = np.argsort(t_end, kind="stable")
    t_end, sitting = t_end[order], sitting[order]
    t_user, t_item, t_min = (ev[c].to_numpy()[order] for c in ("user_id", "item_id", "value"))
    # For labels: what happened in the request itself.
    watched = ev.groupby(["request_id", "item_id"])["value"].sum()

    req = requests[requests["surface"] == "home"].sort_values("ts", kind="stable")
    shown = log.impressions.set_index("request_id").loc[req["request_id"]]
    k = log.config.slate_size
    slate = shown["item_id"].to_numpy().reshape(len(req), k)

    n_u, n_i, n_g = len(log.users), len(it), genre.max() + 1
    plays_ug = np.zeros((n_u, n_g))
    last_ug = np.full((n_u, n_g), -np.inf)
    played = np.zeros((n_u, n_i), bool)
    done = np.zeros((n_u, n_i), bool)
    watched_so_far = np.zeros((n_u, n_i))  # minutes
    plays_i, done_i = np.zeros(n_i), np.zeros(n_i)
    recent = np.zeros(n_i)  # trailing 7 days
    ptr = old = 0
    cols: dict[str, list[np.ndarray]] = {f: [] for f in FEATURES}
    for (u, ts, dev, weekend), items in zip(
        req[["user_id", "ts", "device", "weekend"]].itertuples(index=False), slate
    ):
        while ptr < len(t_end) and t_end[ptr] < ts:
            a, i = t_user[ptr], t_item[ptr]
            watched_so_far[a, i] += t_min[ptr]
            finished = watched_so_far[a, i] >= 0.9 * minutes[i]
            done_i[i] += finished and not done[a, i]
            done[a, i] |= finished
            played[a, i] = True
            last_ug[a, genre[i]] = t_end[ptr]
            plays_ug[a, genre[i]] += sitting[ptr]
            plays_i[i] += sitting[ptr]
            recent[i] += sitting[ptr]
            ptr += 1
        while old < ptr and t_end[old] < ts - 7 * 24:
            recent[t_item[old]] -= sitting[old]
            old += 1
        g = genre[items]
        prev = previous[items]
        cols["similarity"].append(similarity[u, items])
        cols["popularity_7d"].append(recent[items])
        cols["title_finish_rate"].append((done_i[items] + 2.5) / (plays_i[items] + 5))
        cols["genre_share"].append((plays_ug[u, g] + 0.5) / (plays_ug[u].sum() + 0.5 * n_g))
        cols["days_since_genre"].append(np.minimum((ts - last_ug[u, g]) / 24, 60))
        cols["is_next_episode"].append((prev >= 0) & done[u, prev] & ~played[u, items])
        cols["already_played"].append(played[u, items])
        cols["format"].append(fmt[items])
        cols["device"].append(np.full(k, DEVICES.index(dev)))
        cols["minutes"].append(minutes[items])
        cols["weekend"].append(np.full(k, weekend))
    frame = pd.DataFrame({f: np.concatenate(v).astype(np.float32) for f, v in cols.items()})
    frame["request_id"] = np.repeat(req["request_id"].to_numpy(), k)
    frame["user_id"] = np.repeat(req["user_id"].to_numpy(), k)
    frame["item_id"] = slate.ravel()
    frame["position"] = np.tile(np.arange(1, k + 1), len(req))
    frame["explore"] = np.repeat(req["explore"].to_numpy(bool), k)
    clicked = shown["clicked"].to_numpy() == 1
    key = pd.MultiIndex.from_arrays([frame["request_id"], frame["item_id"]])
    share = watched.reindex(key).fillna(0.0).to_numpy() / minutes[frame["item_id"]]
    frame["label"] = np.where(clicked, 1 + (share >= 0.9), 0)
    return RankingRows(frame, np.full(len(req), k))


def fit_ranker(
    rows: RankingRows,
    objective: str = "lambdarank",
    with_position: bool = False,
    extra: Sequence[str] = (),
    **params,
):
    """LightGBM on request groups ("lambdarank") or on pooled rows ("binary").

    with_position adds the logged slot as an input. At serving time, set it to 1 for every
    candidate, so that the model compares titles as if they were all shown in the same slot.
    extra names further columns of ``rows.frame``, e.g., the score of a sequence model. This is
    the cheapest way to use a foundation model: one more feature in a ranker that already exists.

    Trees, learning rate, and seed are those of the LGBMRanker snippet in Part 3, Section 5.
    ``min_child_samples`` is higher than LightGBM's default of 20, because about 1 row in 23 has a
    play here.
    """
    import lightgbm as lgb

    base = dict(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )
    base.update(params)
    x = rows.frame[[*FEATURES, *extra, *(["position"] if with_position else [])]]
    if objective == "lambdarank":
        return lgb.LGBMRanker(objective="lambdarank", **base).fit(x, rows.y, group=rows.group)
    if objective == "binary":
        return lgb.LGBMClassifier(objective="binary", **base).fit(x, (rows.y > 0).astype(int))
    raise ValueError(f"unknown objective {objective!r}")


def predict(model, frame: pd.DataFrame) -> np.ndarray:
    """Scores for candidates. Sort them within a request, never across requests."""
    x = frame.assign(position=1)[list(model.feature_name_)]
    return model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else model.predict(x)


def grouped_ndcg(rows: RankingRows, scores: np.ndarray, k: int = 10) -> np.ndarray:
    """NDCG@k per request. NaN for requests without a play."""
    cuts = np.cumsum(rows.group)[:-1]
    return np.array(
        [graded_ndcg_at_k(y, s, k) for y, s in zip(np.split(rows.y, cuts), np.split(scores, cuts))]
    )
