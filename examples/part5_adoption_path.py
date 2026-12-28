"""Part 5, Section 6, steps 2 and 3: one integration, then a serving check.

    python examples/part5_adoption_path.py               (about 2 minutes)
    python examples/part5_adoption_path.py --worlds 3    (the published table)

The cheapest way to use a sequence model is one more feature in a ranker that you already run.
Three periods keep it honest: the event model learns from days 0 to 20, the ranker from requests
on days 21 to 34, and the test uses requests on days 35 to 41.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from _common import END_DAY, TEST_DAY, epochs, heron, interval, save, section, table
from evorec.cf import ContinueWatching, ItemKNN
from evorec.data import from_heron
from evorec.ranking import build_rows, fit_ranker, grouped_ndcg, predict
from evorec.sequence import EventModel
from evorec.serving import make_queries
from evorec.two_tower import TwoTowerRecommender

FIRST = 21


def slate_scores(model, data, requests, rows, k: int) -> np.ndarray:
    """Score of each shown title, computed from what was known when its request arrived."""
    ordered = requests[requests["surface"] == "home"].sort_values("ts", kind="stable")
    device = ordered["device"].map(["tv", "tablet", "phone"].index).to_numpy()
    q = make_queries(
        data, ordered["user_id"].to_numpy(), ordered["ts"].to_numpy(), device=device, length=50
    )
    items = rows.frame["item_id"].to_numpy().reshape(-1, k)
    out = np.empty(items.shape)
    for part in np.array_split(np.arange(len(q)), len(q) // 1024 + 1):
        s = model.score_queries(q.take(part))
        out[part] = np.take_along_axis(s, items[part], 1)
    return out.ravel()


def latency(model, data, users, as_of: float) -> dict:
    """One request at a time, as an online service would see it. The first calls warm up."""
    ms, cpu = [], []
    for u in users:
        q = make_queries(data, np.array([u]), as_of, length=50)
        start, start_cpu = time.perf_counter(), time.process_time()
        model.score_queries(q)
        ms.append(1000 * (time.perf_counter() - start))
        cpu.append(time.process_time() - start_cpu)
    ms, cpu = np.array(ms[20:]), np.array(cpu[20:])
    return {
        "p50, ms": np.quantile(ms, 0.5),
        "p95, ms": np.quantile(ms, 0.95),
        "CPU seconds per 1,000 requests": 1000 * cpu.mean(),
    }


def one_log(world: int):
    """Train on three periods of one simulated log. Returns NDCG per request and the models."""
    log = heron(world)
    data = from_heron(log, break_at=[FIRST * 24, TEST_DAY * 24])
    early = data.subset(data.ts < FIRST * 24)
    k = log.config.slate_size
    tower = TwoTowerRecommender(epochs=epochs(3), seed=world).fit(early)
    event = EventModel(epochs=epochs(20), seed=world).fit(early)
    rule = ContinueWatching(ItemKNN()).fit(early)
    similarity = tower.score_queries(make_queries(early, np.arange(early.n_users), FIRST * 24))

    r = log.requests
    train_r = r[(r["ts"] >= FIRST * 24) & (r["ts"] < TEST_DAY * 24)]
    test_r = r[(r["ts"] >= TEST_DAY * 24) & (r["ts"] < END_DAY * 24)]
    train, test = (build_rows(log, req, similarity) for req in (train_r, test_r))
    for name, model in (("event", event), ("neighbors", rule.base)):
        for rows, req in ((train, train_r), (test, test_r)):
            rows.frame[name] = slate_scores(model, data, req, rows, k)

    def ranker(*extra: str) -> np.ndarray:
        return predict(fit_ranker(train, extra=extra, n_estimators=epochs(200)), test.frame)

    scores = {
        "event model alone": test.frame["event"].to_numpy(),
        "existing ranker": ranker(),
        "existing ranker + item-to-item score": ranker("neighbors"),
        "existing ranker + event score": ranker("event"),
        "existing ranker + both": ranker("neighbors", "event"),
    }
    ndcg = {name: grouped_ndcg(test, s) for name, s in scores.items()}
    member = test.frame["user_id"].to_numpy()[::k] + world * 1_000_000
    models = {
        "item-to-item + next episode (rule)": rule,
        "two-tower, stored index, exact search": tower,
        "event model, full catalog": event,
    }
    return ndcg, member, test.frame["explore"].to_numpy()[::k], models, data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worlds", type=int, default=1, help="number of simulated logs")
    worlds = p.parse_args().worlds

    runs = [one_log(w) for w in range(worlds)]
    member = np.concatenate([r[1] for r in runs])
    random_slate = np.concatenate([r[2] for r in runs])
    ndcg = {name: np.concatenate([r[0][name] for r in runs]) for name in runs[0][0]}
    base = ndcg["existing ranker"]
    asked = np.isfinite(base)

    section(f"1. One more feature in the existing ranker, {worlds} simulated log(s)")
    rows = []
    for name, v in ndcg.items():
        row = {"ranker": name}
        for slates, k in (("random slates", asked & random_slate), ("logged slates", asked)):
            row[f"NDCG@10, {slates}"] = v[k].mean()
            row[f"gain, {slates}"] = interval((v - base)[k], member[k], sign=True)
        rows.append(row)
    text = table(rows)
    print(text)
    k = asked & random_slate
    extra = ndcg["existing ranker + both"] - ndcg["existing ranker + item-to-item score"]
    each = [
        np.nanmean((r[0]["existing ranker + event score"] - r[0]["existing ranker"])[r[2]])
        for r in runs
    ]
    note = (
        "The item-to-item score reads the same fresh history as the event score, so it is the fair"
        " control: the existing features contain a similarity that is fixed at day 21."
        f" What the event score adds on top of it, random slates: {interval(extra[k], member[k], sign=True)}."
        f" Gain of the event score alone on each log, random slates: {', '.join(f'{x:+.3f}' for x in each)}."
    )
    print("\n" + note)

    section("2. The serving check")
    _, _, _, models, data = runs[0]
    users = np.arange(min(320, data.n_users))
    cost = [
        {"model": name, **latency(m, data, users, TEST_DAY * 24.0)} for name, m in models.items()
    ]
    cost_text = table(cost, 2)
    print(cost_text)
    print("Python on a CPU with 1,000 titles. Repeat this check with your catalog and hardware.")
    save(
        "part5_adoption_path.md",
        f"# Part 5: the event model as one feature in an existing ranker\n\nSimulated logs: {worlds}.\n\n"
        + text
        + "\n\n"
        + note
        + "\n\n## Latency, one request at a time\n\n"
        + cost_text,
    )


if __name__ == "__main__":
    main()
