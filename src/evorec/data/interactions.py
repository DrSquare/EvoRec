"""One common format, so that every model in the series trains on the same rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from .heron import DEVICES, HeronLog, next_in_series

ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


@dataclass(frozen=True)
class ItemTable:
    """What is known about a title before anyone plays it."""

    title: np.ndarray
    genre: np.ndarray  # int code of the main genre
    genre_names: list[str]
    text: np.ndarray  # metadata written as words
    release: np.ndarray  # hours since the start of the log
    series: np.ndarray  # series ID, or -1
    next_episode: np.ndarray  # title that follows this one in its series, or -1

    def __len__(self) -> int:
        return len(self.title)

    @cached_property
    def content_matrix(self) -> np.ndarray:
        """L2-normalized TF-IDF of the metadata text (dense; catalogs here are small)."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(token_pattern=r"[^\s]+", sublinear_tf=True)
        return vec.fit_transform(self.text).toarray().astype(np.float32)


@dataclass(frozen=True)
class Interactions:
    """Plays sorted by time. ``value`` is the training weight of the event (minutes or rating)."""

    user: np.ndarray
    item: np.ndarray
    ts: np.ndarray  # hours since the start of the log, when the title was chosen
    end: np.ndarray  # hours, when the outcome (minutes, finished) became known
    value: np.ndarray
    finished: np.ndarray
    device: np.ndarray  # int code, 0 when unknown
    autoplay: np.ndarray  # started by the player, so no list was requested
    n_users: int
    items: ItemTable

    def __post_init__(self):
        if len(self.ts) > 1 and np.any(np.diff(self.ts) < 0):
            raise ValueError("interactions must be sorted by time")

    def __len__(self) -> int:
        return len(self.user)

    @property
    def n_items(self) -> int:
        return len(self.items)

    def subset(self, mask: np.ndarray) -> Interactions:
        columns = ("user", "item", "ts", "end", "value", "finished", "device", "autoplay")
        keep = {k: getattr(self, k)[mask] for k in columns}
        return replace(self, **keep)

    def matrix(self, binary: bool = True):
        """Member by title sparse matrix. Repeated plays count once if ``binary``."""
        from scipy.sparse import csr_matrix

        m = csr_matrix(
            (np.ones(len(self)), (self.user, self.item)), shape=(self.n_users, self.n_items)
        )
        if binary:
            m.data[:] = 1.0
        return m

    def histories(self) -> list[np.ndarray]:
        """Row numbers of each member's events, oldest first."""
        order = np.argsort(self.user, kind="stable")
        cuts = np.searchsorted(self.user[order], np.arange(1, self.n_users))
        return np.split(order, cuts)

    def popularity(self) -> np.ndarray:
        return np.bincount(self.item, minlength=self.n_items).astype(float)


def from_heron(log: HeronLog, break_at: Sequence[float] = ()) -> Interactions:
    """Turn the raw Heron log into one row per token, using the merge rule of Part 4.

    A token never spans two requests, see ``merge_log``. Pass the train/test cutoffs in
    ``break_at`` so that no token spans two periods either.
    """
    from ..tokenization import merge_log

    it = log.items
    merged = merge_log(
        log.events, it["minutes"].to_numpy(float), break_at=break_at, within_request=True
    )
    names = list(dict.fromkeys(it["genre"]))
    table = ItemTable(
        title=it["title"].to_numpy(str),
        genre=it["genre"].map(names.index).to_numpy(),
        genre_names=names,
        text=(it["synopsis"] + " " + it["format"] + " " + it["country"]).to_numpy(str),
        release=it["release_day"].to_numpy(float) * 24,
        series=it["series_id"].to_numpy(),
        next_episode=next_in_series(it["series_id"].to_numpy()),
    )
    return Interactions(
        user=merged["user_id"].to_numpy(),
        item=merged["item_id"].to_numpy(),
        ts=merged["ts"].to_numpy(),
        end=merged["end_ts"].to_numpy(),
        value=merged["minutes"].to_numpy(),
        finished=merged["finished"].to_numpy(bool),
        device=merged["device"].map(DEVICES.index).to_numpy(),
        autoplay=(merged["source"] == "autoplay").to_numpy(),
        n_users=len(log.users),
        items=table,
    )


def load_movielens_100k(path: str | Path, min_rating: float = 4.0) -> Interactions:
    """Read MovieLens-100K from a local folder and keep ratings of at least ``min_rating``.

    Two layouts work: the original GroupLens files (``u.data``, ``u.item``) and RecBole atomic
    files (``ml-100k.inter``, ``ml-100k.item``). The data may not be redistributed, so this
    repository does not ship it. Download it from ``ML100K_URL`` after reading its license.

    Please note that a MovieLens timestamp records when the rating was typed, often many per
    minute, so the order is a weak proxy for viewing order.
    """
    root = Path(path)
    if (root / "u.data").exists():
        r = pd.read_csv(root / "u.data", sep="\t", names=["user", "item", "rating", "ts"])
        flags = [
            "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
            "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
            "Romance", "Sci-Fi", "Thriller", "War", "Western",
        ]  # fmt: skip
        cols = ["item", "title", "date", "video", "url", *flags]
        m = pd.read_csv(root / "u.item", sep="|", names=cols, encoding="latin-1")
        year = m["title"].str.extract(r"\((\d{4})\)\s*$")[0].fillna("0")
        m["year"] = year
        m["title"] = m["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True)
        m["genres"] = [" ".join(f for f in flags if row[f] == 1) for _, row in m.iterrows()]
    elif (root / "ml-100k.inter").exists():
        r = pd.read_csv(root / "ml-100k.inter", sep="\t")
        r.columns = ["user", "item", "rating", "ts"]
        m = pd.read_csv(root / "ml-100k.item", sep="\t")
        m.columns = ["item", "title", "year", "genres"]
        m["genres"] = m["genres"].fillna("unknown")
    else:
        raise FileNotFoundError(f"no MovieLens-100K files in {root}. Source: {ML100K_URL}")

    m = m.sort_values("item").reset_index(drop=True)
    r = r[r["rating"] >= min_rating].sort_values(["ts", "user", "item"], kind="stable")
    code = {raw: j for j, raw in enumerate(m["item"])}
    users = {raw: j for j, raw in enumerate(sorted(r["user"].unique()))}
    main = m["genres"].str.split().str[0].fillna("unknown")
    names = sorted(main.unique())
    ts = (r["ts"].to_numpy(float) - r["ts"].min()) / 3600
    item = r["item"].map(code).to_numpy()
    first_seen = np.full(len(m), 0.0)  # release dates precede the log for nearly all titles
    decade = m["year"].astype(str).str[:3] + "0s"
    table = ItemTable(
        title=m["title"].to_numpy(str),
        genre=main.map(names.index).to_numpy(),
        genre_names=names,
        text=(m["genres"].str.lower() + " " + decade).to_numpy(str),
        release=first_seen,
        series=np.full(len(m), -1),
        next_episode=np.full(len(m), -1),
    )
    return Interactions(
        user=r["user"].map(users).to_numpy(),
        item=item,
        ts=ts,
        end=ts,
        value=r["rating"].to_numpy(float),
        finished=np.ones(len(r), bool),
        device=np.zeros(len(r), int),
        autoplay=np.zeros(len(r), bool),
        n_users=len(users),
        items=table,
    )
