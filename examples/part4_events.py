"""Part 4, Sections 2, 3, 5, and 8: tokens, event models, and new titles.

python examples/part4_events.py        (about 13 minutes; eleven models are trained)
"""

from __future__ import annotations

import numpy as np
import torch

from _common import END_DAY, TEST_DAY, epochs, fresh_row, heron, heron_split, save, section, table
from evorec import toy
from evorec.benchmark import heron_eligibility
from evorec.cf import ContinueWatching, ItemKNN
from evorec.sequence import EventModel
from evorec.serving import evaluate_at_cache_age, procrustes_align
from evorec.tokenization import RawEvent, tokenize, training_steps

DAY = {d: i for i, d in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])}


def toby_events() -> list[RawEvent]:
    device = {"Sat": "tablet"}
    return [
        RawEvent(DAY[d] * 24 + h, title, action, value, device.get(d, "tv"), d in ("Sat", "Sun"))
        for d, h, title, action, value in toy.TOBY_WEEK
    ]


def main() -> None:
    section("1. Seven raw events become three tokens")
    events = toby_events()
    for e in events:
        print(f"  {e.title:10s} {e.action:10s} {e.value:g}")
    tokens = tokenize(events, toy.TOBY_RUNTIME)
    print()
    for t in tokens:
        o = t.outcome
        note = [f"{o.minutes:g} min", f"{o.sessions} session{'s' * (o.sessions > 1)}"]
        note += ["finished" if o.finished else "unfinished"]
        note += ["thumbs up"] * o.thumbs_up + ["trailer seen"] * o.trailer_seen
        print(f"  {t.title:10s} {', '.join(note)}")

    section("2. What the model may read to predict the last step")
    step = training_steps(tokens)[-1]
    print(f"earlier outcomes: {[(t.title, t.outcome.minutes) for t in step.history]}")
    print(f"current request:  device={step.request.device}, weekend={step.request.weekend}")
    print(f"label:            {step.label} (its 30 minutes are not an input)")

    log = heron()
    data, split = heron_split(log)
    eligible = heron_eligibility(log, END_DAY * 24)
    start = TEST_DAY * 24
    cold = split.cold_items()

    section("3. Where does the gain of an event model come from? (fresh lists)")
    e = epochs(20)
    full = EventModel(epochs=e).fit(split.train)
    models = {
        "item-to-item": ItemKNN().fit(split.train),
        "item-to-item + next episode (rule)": ContinueWatching(ItemKNN()).fit(split.train),
        "event model": full,
        "event model, another seed": EventModel(epochs=e, seed=1).fit(split.train),
        "event model, no outcomes": EventModel(epochs=e, use_outcomes=False).fit(split.train),
        "event model, no request features": EventModel(epochs=e, use_request=False).fit(
            split.train
        ),
        "event model, IDs only": EventModel(epochs=e, features="id").fit(split.train),
        "event model, equal event weights": EventModel(epochs=e, weight_events=False).fit(
            split.train
        ),
        "event model, no genre target": EventModel(epochs=e, genre_weight=0.0).fit(split.train),
    }
    fresh = {n: evaluate_at_cache_age(m, data, start, 0.0, eligible) for n, m in models.items()}
    rule = fresh["item-to-item + next episode (rule)"]
    new = cold[data.item[rule["play"]]]
    rows = []
    for name, r in fresh.items():
        recall = r["recall@10"][new].mean() if new.any() else 0.0
        rows.append({"model": name, **fresh_row(r, rule), "Recall@10, new titles": recall})
    text = table(rows)
    print(text)
    note = (
        f"{len(new):,} first plays that a member requested in the test week. "
        f"{rule['next_episode'].mean():.1%} are the next episode of the previous title, "
        f"and {new.mean():.1%} are titles without a play in training."
    )
    print("\n" + note)

    section("4. Does order matter? One target per example, past in true or random order")
    one = dict(epochs=e, single_target=4, batch=256)
    order = {
        "true order": EventModel(**one).fit(split.train),
        "past shuffled": EventModel(shuffle_history=True, **one).fit(split.train),
    }
    order_rows = []
    for name, m in order.items():
        r = evaluate_at_cache_age(m, data, start, 0.0, eligible)
        order_rows.append({"history": name, **fresh_row(r)})
    order_text = table(order_rows)
    print(order_text)

    section("5. Light and heavy members")
    events = np.bincount(split.train.user, minlength=split.train.n_users)[rule["user"]]
    groups = {
        "10 or fewer": events <= 10,
        "11 to 30": (events > 10) & (events <= 30),
        "31 or more": events > 30,
    }
    by_history = [
        {
            "events in training": g,
            "plays": int(k.sum()),
            **{n: fresh[n]["mrr"][k].mean() for n in ("item-to-item", "event model")},
            "rule": rule["mrr"][k].mean(),
        }
        for g, k in groups.items()
        if k.any()
    ]
    print(table(by_history))

    section("6. A title moves from its metadata to its ID as it ages")
    ages = torch.tensor([0.0, 1.0, 7.0, 30.0])

    def share(gate):
        return torch.sigmoid(gate[0] + torch.nn.functional.softplus(gate[1]) * torch.log1p(ages))

    first, last = share(torch.tensor([-1.0, 1.0])), share(full.net.gate.detach())
    print(
        table(
            [
                {
                    "age in days": int(d),
                    "weight on the ID, start": float(x),
                    "after training": float(y),
                }
                for d, x, y in zip(ages, first, last)
            ],
            2,
        )
    )
    print(
        "The shape is a choice that I made in the starting values. Training barely moves it here."
    )

    section("7. Two trainings give two spaces")
    other = models["event model, another seed"]
    known = np.flatnonzero(~cold)
    old, new_space = (m.net.id.weight.detach().numpy()[known] for m in (full, other))
    # The map is fitted on every second title and checked on the others.
    r = procrustes_align(new_space[::2], old[::2])

    def cosine(x, y):
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        y = y / np.linalg.norm(y, axis=1, keepdims=True)
        return float((x * y).sum(1).mean())

    print(f"cosine of the same title across trainings:  {cosine(new_space[1::2], old[1::2]):+.2f}")
    print(
        f"after an orthogonal map (held-out titles):  {cosine(new_space[1::2] @ r, old[1::2]):+.2f}"
    )
    save(
        "part4_events.md",
        "# Part 4: event model on the Heron test week, fresh lists\n\n"
        + text
        + "\n\n"
        + note
        + "\n\nThe row with another seed shows how much two trainings of the same model differ. Read"
        " smaller differences between the ablations as noise."
        + "\n\n## Order of the history, one target per training example\n\n"
        + order_text
        + "\n\nThese two models see fewer targets than the ones above, so compare them only with each"
        " other." + "\n\n## MRR by the length of the member's history\n\n" + table(by_history),
    )


if __name__ == "__main__":
    main()
