"""A small simulated version of Heron, the hypothetical video service in the articles.

The simulator writes the four tables of Part 2 (user, item, event, context) plus the exposure
log, because "the missing log cannot be rebuilt afterward". It also keeps the ground truth
(true utilities, examined slots), which a real service never sees. Use the ground truth to
check an estimator, never as a model input.

What drives behavior here, so that you can judge which model should win and why:

* Taste: each member mixes a few genres and has an idiosyncratic vector.
* Order: members have a current mood, and series are watched in sequence. Matrix
  factorization cannot see either of these.
* Content: genre and topic are visible in the synopsis. Quality and part of the title
  vector are not, so content alone cannot explain which title becomes a hit.
* Bias: a logging policy picks the 20 slots, and members only look at the first few.

These are design choices. A model that wins on this log has shown that it can use the
signals above. It has not shown that real members behave this way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GENRES: dict[str, dict[str, str]] = {
    "mystery": {
        "slow-burn": "detective village secret letter fog patience",
        "noir": "rain alley jazz betrayal cigarette shadow",
        "courtroom": "witness verdict lawyer alibi testimony jury",
    },
    "documentary": {
        "nature": "ocean whale migration glacier forest reef",
        "history": "archive empire letters war museum portrait",
        "science": "telescope particle experiment brain laboratory signal",
    },
    "comedy": {
        "romcom": "wedding neighbor kiss airport mistake dinner",
        "workplace": "office printer boss meeting coffee intern",
        "standup": "stage microphone tour crowd punchline club",
    },
    "drama": {
        "family": "mother farm inheritance winter kitchen reunion",
        "medical": "hospital surgeon ward diagnosis nightshift ambulance",
        "period": "manor carriage estate governess ballroom debt",
    },
    "action": {
        "heist": "vault crew getaway blueprint casino decoy",
        "spy": "agent passport embassy cipher rooftop extraction",
        "disaster": "volcano rescue bridge storm evacuation helicopter",
    },
    "scifi": {
        "space": "orbit colony airlock captain nebula beacon",
        "ai": "android circuit upload memory server awakening",
        "timeloop": "paradox clock yesterday repeat timeline wormhole",
    },
    "cooking": {
        "competition": "judges apron timer plating elimination finale",
        "travel": "market spice street noodle harvest village",
        "baking": "sourdough oven butter pastry flour frosting",
    },
    "kids": {
        "animals": "puppy barn penguin friend parade picnic",
        "adventure": "treasure island map kite pirate treehouse",
        "learning": "alphabet counting colors song puzzle robot",
    },
}
GENRE_NAMES = list(GENRES)
TOPIC_NAMES = [f"{g}/{t}" for g in GENRES for t in GENRES[g]]
FORMATS = ["film", "episode", "clip"]
DEVICES = ["tv", "tablet", "phone"]
COUNTRIES = ["US", "KR", "GB", "FR", "BR"]
_ADJ = "Silent Golden Broken Hidden Last Crimson Distant Paper Hollow Bright Second Quiet".split()
_NOUN = (
    "Harbor River Garden Signal Letter Winter Station Mirror Orchard Summit Lantern Road".split()
)


@dataclass(frozen=True)
class HeronConfig:
    """Volumes are 1/1000 of the article's Heron so that everything runs on a laptop."""

    n_users: int = 2000
    n_items: int = 1000
    n_days: int = 42
    dim: int = 8
    slate_size: int = 20
    new_item_share: float = 0.20  # share of titles released after day 0
    new_user_share: float = 0.10  # share of members who join after day 0
    kids_share: float = 0.05  # profiles that may only see non-mature titles
    explore_share: float = 0.10  # requests that get a uniformly random slate
    search_share: float = 0.20  # sessions that start with an intent, not a slate
    holdout_share: float = 0.0  # members whose slates are popular titles only, never personalized
    seed: int = 7


@dataclass
class World:
    """Ground truth. Hidden from every model in this repository."""

    taste: np.ndarray
    item_vec: np.ndarray
    quality: np.ndarray
    genre_mix: np.ndarray
    device_format: np.ndarray

    def base_utility(self, users: np.ndarray, items: np.ndarray | None = None) -> np.ndarray:
        """Long-run appeal without mood, series, device, or novelty effects."""
        v = self.item_vec if items is None else self.item_vec[items]
        b = self.quality if items is None else self.quality[items]
        return self.taste[users] @ v.T + b


@dataclass
class HeronLog:
    config: HeronConfig
    users: pd.DataFrame
    items: pd.DataFrame
    requests: pd.DataFrame
    impressions: pd.DataFrame
    events: pd.DataFrame
    world: World = field(repr=False)


def next_in_series(series: np.ndarray) -> np.ndarray:
    """Index of the next episode for each title, or -1. Episodes are stored in order."""
    out = np.full(len(series), -1)
    follows = np.flatnonzero((series[1:] == series[:-1]) & (series[1:] >= 0))
    out[follows] = follows + 1
    return out


def _make_items(cfg: HeronConfig, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    n_genre, n_topic = len(GENRE_NAMES), len(TOPIC_NAMES)
    genre_vec = np.linalg.qr(rng.normal(size=(max(cfg.dim, n_genre), cfg.dim)))[0][:n_genre]
    topic_vec = rng.normal(size=(n_topic, cfg.dim))
    topic_vec /= np.linalg.norm(topic_vec, axis=1, keepdims=True)

    rows, vecs, series = [], [], 0
    while len(rows) < cfg.n_items:
        topic = int(rng.integers(n_topic))
        gname, tname = TOPIC_NAMES[topic].split("/")
        genre = GENRE_NAMES.index(gname)
        fmt = str(rng.choice(FORMATS, p=[0.55, 0.20, 0.25]))
        n_ep = int(rng.integers(3, 7)) if fmt == "episode" else 1
        stem = f"{rng.choice(_ADJ)} {rng.choice(_NOUN)}"
        country = str(rng.choice(COUNTRIES, p=[0.45, 0.2, 0.15, 0.1, 0.1]))
        words = GENRES[gname][tname].split()
        base = genre_vec[genre] + 0.7 * topic_vec[topic] + 0.35 * rng.normal(size=cfg.dim)
        release = int(rng.integers(1, cfg.n_days)) if rng.random() < cfg.new_item_share else 0
        sid = series if fmt == "episode" else -1
        series += fmt == "episode"
        for ep in range(n_ep):
            if len(rows) == cfg.n_items:
                break
            minutes = {"film": rng.integers(80, 140), "episode": rng.integers(35, 55)}.get(
                fmt, rng.integers(4, 15)
            )
            synopsis = " ".join(rng.choice(words, size=4, replace=False))
            rows.append(
                dict(
                    item_id=len(rows),
                    title=stem if sid < 0 else f"{stem} E{ep + 1}",
                    genre=gname,
                    topic=tname,
                    format=fmt,
                    country=country,
                    minutes=int(minutes),
                    mature=bool(gname not in ("kids", "documentary", "cooking")),
                    release_day=release,
                    series_id=sid,
                    episode=ep,
                    synopsis=f"{gname} {tname} {synopsis}",
                )
            )
            vecs.append(base + 0.10 * rng.normal(size=cfg.dim))
    items = pd.DataFrame(rows)

    # Harbor Lights (Parts 3 to 5): a slow-burn mystery added in the last week, no plays yet.
    slot = int(items.index[items["format"] == "film"][-1])
    items.loc[
        slot,
        ["title", "genre", "topic", "country", "minutes", "mature", "release_day", "synopsis"],
    ] = [
        "Harbor Lights",
        "mystery",
        "slow-burn",
        "US",
        104,
        True,
        cfg.n_days - 7,
        "mystery slow-burn detective village secret fog",
    ]
    vecs[slot] = (
        genre_vec[GENRE_NAMES.index("mystery")]
        + 0.7 * topic_vec[TOPIC_NAMES.index("mystery/slow-burn")]
        + 0.35 * rng.normal(size=cfg.dim)
    )
    return items, np.asarray(vecs)


def _make_users(
    cfg: HeronConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    n, n_genre = cfg.n_users, len(GENRE_NAMES)
    mix = rng.dirichlet(np.full(n_genre, 0.35), size=n)
    is_kid = rng.random(n) < cfg.kids_share
    is_kid[0] = False
    kid_mix = np.array([0, 0.15, 0, 0, 0, 0, 0.10, 0.75])
    mix[is_kid] = 0.3 * mix[is_kid] + 0.7 * kid_mix
    mix[0] = 0.02  # member 0 is Toby: slow mysteries first, documentaries second
    mix[0, GENRE_NAMES.index("mystery")] = 0.60
    mix[0, GENRE_NAMES.index("documentary")] = 0.28
    mix /= mix.sum(1, keepdims=True)
    join = np.where(rng.random(n) < cfg.new_user_share, rng.integers(1, cfg.n_days, n), 0)
    join[0] = 0
    rate = np.clip(rng.lognormal(mean=-1.25, sigma=0.7, size=n), 0.03, 0.95)
    rate[0] = 0.5
    device_mix = rng.dirichlet([2.0, 0.8, 1.2], size=n)
    users = pd.DataFrame(
        dict(
            user_id=np.arange(n),
            name=["Toby"] + [f"member_{i}" for i in range(1, n)],
            country=rng.choice(COUNTRIES, size=n, p=[0.45, 0.2, 0.15, 0.1, 0.1]),
            kids_profile=is_kid,
            join_day=join,
            sessions_per_slot=rate,
        )
    )
    return users, mix, device_mix


def simulate(config: HeronConfig | None = None) -> HeronLog:
    """Run the service for ``n_days`` with three session slots a day and return all tables."""
    cfg = config or HeronConfig()
    if cfg.n_items < cfg.slate_size * 4:
        raise ValueError("n_items must be at least four times slate_size")
    rng = np.random.default_rng(cfg.seed)
    items, item_vec = _make_items(cfg, rng)
    users, mix, device_mix = _make_users(cfg, rng)
    n_u, n_i, n_g = cfg.n_users, cfg.n_items, len(GENRE_NAMES)

    genre = items["genre"].map(GENRE_NAMES.index).to_numpy()
    fmt = items["format"].map(FORMATS.index).to_numpy()
    minutes = items["minutes"].to_numpy(float)
    release = items["release_day"].to_numpy()
    mature = items["mature"].to_numpy(bool)
    series = items["series_id"].to_numpy()
    next_ep = next_in_series(series)
    first_ep = items["episode"].to_numpy() == 0

    # A member's taste is the mix of genre directions plus an idiosyncratic part.
    genre_dir = np.stack([item_vec[genre == g].mean(0) for g in range(n_g)])
    taste = 4.5 * mix @ genre_dir + 0.45 * rng.normal(size=(n_u, cfg.dim))
    quality = rng.normal(0, 0.7, n_i)
    # rows: tv, tablet, phone; columns: film, episode, clip
    device_format = np.array([[0.6, 0.3, -1.0], [0.2, 0.4, 0.0], [-0.8, 0.0, 0.9]])
    world = World(taste, item_vec, quality, mix, device_format)

    kids = users["kids_profile"].to_numpy(bool)
    join = users["join_day"].to_numpy()
    rate = users["sessions_per_slot"].to_numpy()
    seen = np.zeros((n_u, n_i), bool)
    genre_count = np.zeros((n_u, n_g))
    pop = np.zeros(n_i)
    # A separate generator, so that holdout_share=0 gives the same log as without the option. With
    # a holdout, all later draws change, also for the other members.
    holdout = np.random.default_rng([cfg.seed, 1]).random(n_u) < cfg.holdout_share
    users["holdout"] = holdout
    pending = np.full(n_u, -1)  # next episode waiting for this member
    mood = np.array([rng.choice(n_g, p=m) for m in mix])

    req_rows, imp_rows, ev_rows = [], [], []
    request_id = 0

    def log_event(u, i, ts, kind, value, dev, rid, source):
        ev_rows.append((u, i, ts, kind, value, dev, rid, source))

    for day in range(cfg.n_days):
        weekend = day % 7 >= 5  # day 0 is a Monday
        released = release <= day
        for hour, weight in ((12, 0.5), (18, 0.9), (20, 1.2 if weekend else 1.0)):
            active = np.flatnonzero((rng.random(n_u) < rate * weight) & (join <= day))
            if active.size == 0:
                continue
            a = active.size
            dev = (device_mix[active].cumsum(1) < rng.random((a, 1))).sum(1).clip(0, 2)
            ts = day * 24 + hour + rng.uniform(0, 1.0, a)
            allowed = released[None] & ~(kids[active][:, None] & mature[None])

            util = taste[active] @ item_vec.T + quality[None]
            util += 1.8 * (genre[None] == mood[active][:, None])
            util += device_format[dev][:, fmt]
            util -= 3.5 * seen[active]
            util -= 1.5 * (~first_ep)[None]  # nobody starts a series at episode 4 ...
            has_next = pending[active] >= 0
            util[np.flatnonzero(has_next), pending[active][has_next]] += 5.5  # ... in order
            util[~allowed] = -np.inf

            # Logging policy: popularity and genre affinity, seen through noise.
            pop_z = np.log1p(pop) - np.log1p(pop[released]).mean()
            personal = ~holdout[active]
            affinity = np.log1p(genre_count[active])[:, genre] * personal[:, None]
            score = 0.8 * pop_z[None] + 0.9 * affinity
            score = score + rng.gumbel(size=(a, n_i)) * 0.9 - 6.0 * seen[active]
            shows_next = has_next & (rng.random(a) < 0.7) & personal  # a "Continue watching" slot
            score[np.flatnonzero(shows_next), pending[active][shows_next]] += 8.0
            explore = rng.random(a) < cfg.explore_share
            score[explore] = rng.random((explore.sum(), n_i))
            score[~allowed] = -np.inf
            k = cfg.slate_size
            top = np.argpartition(-score, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(score, top, 1), axis=1)
            slate = np.take_along_axis(top, order, 1)

            search = rng.random(a) < cfg.search_share
            depth = np.minimum(rng.geometric(0.13, a), k)
            slate_util = np.take_along_axis(util, slate, 1)
            examined = np.arange(k)[None] < depth[:, None]
            noisy = np.where(examined, slate_util + rng.gumbel(size=(a, k)), -np.inf)
            outside = 1.6 + rng.gumbel(size=a)
            pick_slot = noisy.argmax(1)
            clicked = (noisy.max(1) > outside) & ~search
            organic = (util + rng.gumbel(size=(a, n_i))).argmax(1)

            for r in range(a):
                u, d, t, rid = int(active[r]), int(dev[r]), float(ts[r]), request_id
                request_id += 1
                surface = "search" if search[r] else "home"
                req_rows.append(
                    (rid, u, t, d, weekend, surface, bool(explore[r] and not search[r]))
                )
                played = -1
                if search[r]:
                    played, source = int(organic[r]), "search"
                else:
                    if clicked[r]:
                        played, source = int(slate[r, pick_slot[r]]), "home"
                    imp_rows.append(
                        (rid, slate[r], examined[r], pick_slot[r] if clicked[r] else -1)
                    )
                    if rng.random() < 0.2:  # a hover is noise
                        j = int(slate[r, rng.integers(depth[r])])
                        log_event(u, j, t + 0.01, "hover", rng.uniform(1, 4), d, rid, "home")
                if played < 0:
                    if rng.random() < 0.25:
                        mood[u] = rng.choice(n_g, p=mix[u])
                    continue

                # Watch, and keep going to the next episode while the member is in the mood.
                clock, item, value = t + 0.05, played, util[r, played]
                while True:
                    frac = 1 / (1 + np.exp(-(0.45 * value - 0.6 + rng.normal(0, 0.8))))
                    watched = minutes[item] * min(1.0, frac * 1.15)
                    done = watched >= 0.9 * minutes[item]
                    if fmt[item] == 0 and rng.random() < 0.15:
                        log_event(u, item, clock - 0.02, "trailer", 2.0, d, rid, source)
                    if watched > 30 and rng.random() < 0.25:  # two partial plays
                        cut = rng.uniform(0.2, 0.6)
                        log_event(u, item, clock, "play", watched * cut, d, rid, source)
                        clock += watched * cut / 60 + 0.5
                        log_event(u, item, clock, "play", watched * (1 - cut), d, rid, source)
                        clock += watched * (1 - cut) / 60
                    else:
                        log_event(u, item, clock, "play", watched, d, rid, source)
                        clock += watched / 60
                    if done and rng.random() < 0.2:
                        log_event(u, item, clock, "thumbs_up", 1.0, d, rid, source)
                    seen[u, item] = True
                    genre_count[u, genre[item]] += 1
                    pop[item] += 1
                    if done:
                        pending[u] = next_ep[item]
                        if pending[u] >= 0 and seen[u, pending[u]]:
                            pending[u] = -1
                    roll = rng.random()
                    if roll < 0.55:
                        mood[u] = genre[item]  # interest carries over to the next session
                    elif roll < 0.75:
                        mood[u] = rng.choice(n_g, p=mix[u])
                    if done and pending[u] >= 0 and rng.random() < 0.35:
                        item, source = int(pending[u]), "autoplay"
                        if clock <= day * 24 + 23.5:
                            continue
                    break

    requests = pd.DataFrame(
        req_rows, columns=["request_id", "user_id", "ts", "device", "weekend", "surface", "explore"]
    )
    requests["device"] = requests["device"].map(lambda d: DEVICES[d])
    k = cfg.slate_size
    impressions = pd.DataFrame(
        dict(
            request_id=np.repeat([r[0] for r in imp_rows], k),
            position=np.tile(np.arange(1, k + 1), len(imp_rows)),
            item_id=np.concatenate([r[1] for r in imp_rows]),
            clicked=np.concatenate([np.arange(k) == r[3] for r in imp_rows]).astype(np.int8),
            examined_truth=np.concatenate([r[2] for r in imp_rows]),
        )
    )
    events = pd.DataFrame(
        ev_rows,
        columns=["user_id", "item_id", "ts", "type", "value", "device", "request_id", "source"],
    )
    events["device"] = events["device"].map(lambda d: DEVICES[d])
    events = events.sort_values(["ts", "user_id"], kind="stable").reset_index(drop=True)
    events.insert(0, "event_id", np.arange(len(events)))
    return HeronLog(cfg, users, items, requests, impressions, events, world)
