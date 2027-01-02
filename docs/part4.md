# Part 4: one shared model on the sequence of events

Article: Part 4 (forthcoming). Code: [`tokenization.py`](../src/evorec/tokenization.py), [`sequence.py`](../src/evorec/sequence.py), [`semantic_id.py`](../src/evorec/semantic_id.py), [`scaling.py`](../src/evorec/scaling.py), and [`serving.py`](../src/evorec/serving.py). Examples: [`part4_events.py`](../examples/part4_events.py) (13 minutes), [`part4_cache_age.py`](../examples/part4_cache_age.py) (4 minutes), [`part4_semantic_ids.py`](../examples/part4_semantic_ids.py) (4 minutes), and [`part4_scaling.py`](../examples/part4_scaling.py) (6 minutes).

The examples of this part train a small transformer, so they take minutes and not seconds. The blocks below run at once, and I suggest reading them first. Set `EVOREC_SMALL=1` to run any example on a tiny log in less than a minute. The numbers then mean nothing, but you can follow every step.

## 1. Seven events become three tokens (article Section 3, Figure 2)

`toy.TOBY_WEEK` is the week in Figure 2, with a trailer, two sittings of Mystery A, and a 2-second hover.

```python
from evorec import toy
from evorec.tokenization import RawEvent, tokenize, training_steps

days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
events = [
    RawEvent(days.index(day) * 24 + hour, title, action, value)
    for day, hour, title, action, value in toy.TOBY_WEEK
]
tokens = tokenize(events, runtime=toy.TOBY_RUNTIME)
print(f"{len(events)} events, {len(tokens)} tokens")
for t in tokens:
    o = t.outcome
    print(f"{t.title:10s}{o.minutes:4.0f} min, {o.sessions} sitting(s), finished: {o.finished}")
```

```text
7 events, 3 tokens
Mystery A   93 min, 2 sitting(s), finished: True
Docu B      48 min, 1 sitting(s), finished: True
Mystery D   30 min, 1 sitting(s), finished: False
```

The merge keeps the total minutes and the number of sittings. Without the second number, the fact that Toby came back to finish Mystery A would be lost.

## 2. What the model may use (article Section 3, Figure 3)

`training_steps` pairs the outcomes of earlier steps with the request-time features of the current one. The outcome of the current step is not an input.

```python
step = training_steps(tokens)[-1]
print("outcomes the model has seen:", [(t.title, t.outcome.minutes) for t in step.history])
print("title to predict:", step.label)
print("fields of the request:", sorted(vars(step.request)))
```

```text
outcomes the model has seen: [('Mystery A', 93.0), ('Docu B', 48.0)]
title to predict: Mystery D
fields of the request: ['device', 'ts', 'weekend']
```

The 30 minutes that Toby watched of Mystery D are not in this list. [`test_no_leakage.py`](../tests/test_no_leakage.py) makes the same check for the full event model, by changing the future of a log and verifying that no input moves.

## 3. Semantic IDs (article Section 5, Figure 4)

```python
from evorec.semantic_id import shared_prefix

for title, code in toy.SEMANTIC_IDS.items():
    shared = shared_prefix(code, toy.SEMANTIC_IDS["Mystery A"])
    print(f"{title:10s}{str(code):14s}shares {shared} code(s) with Mystery A")
```

```text
Mystery A (5, 25, 78)   shares 3 code(s) with Mystery A
Mystery D (5, 25, 55)   shares 2 code(s) with Mystery A
Docu B    (12, 3, 40)   shares 0 code(s) with Mystery A
```

The article says that a new title with the prefix (5, 25) inherits what the model knows about that region. [`part4_semantic_ids.py`](../examples/part4_semantic_ids.py) shows that one more step is needed. On Heron, recall on new titles was 0.000, because the model had never written the last digit of a new title. When the titles under a prefix share its probability equally, recall is 0.027. The overall NDCG@10 is 0.176, and item-to-item filtering has 0.212.

## 4. Training weights for a cached list (article Section 6, Figure 5)

```python
from evorec.serving import decay_weight

for half_life in (12, 2):
    weights = decay_weight([2, 10, 30], half_life)
    print(f"half-life {half_life:2d} h:", ", ".join(f"{w:.2f}" for w in weights))
```

```text
half-life 12 h: 0.89, 0.56, 0.18
half-life  2 h: 0.50, 0.03, 0.00
```

A title watched 30 hours after the list was computed still gets a weight of 0.18 with a half-life of 12 hours, and nothing with a half-life of 2 hours. On Heron, this objective did not beat the next-title objective at any cache age up to 48 hours. [`findings.md`](findings.md) discusses why I do not read this as evidence against the Netflix result.

## 5. Is the ceiling near? (article Section 6)

`fit_power_law` fits the curve with an intercept that the article describes, and `ceiling_interval` shows how far the noise in each score can move the ceiling.

```python
import numpy as np
from evorec.scaling import fit_power_law

parameters = np.array([12_977, 27_833, 66_761, 181_481, 558_377])
mrr = np.array([0.075, 0.111, 0.145, 0.154, 0.153])
for n in (3, 5):
    print(f"ceiling from {n} model sizes: {fit_power_law(parameters[:n], mrr[:n]).ceiling:.2f}")
```

```text
ceiling from 3 model sizes: 0.29
ceiling from 5 model sizes: 0.16
```

The scores come from [`results/part4_scaling.md`](../results/part4_scaling.md), where the ceiling from three sizes is 0.277. The value here is 0.29, and the only difference is that I rounded the scores to three digits. With three sizes, the 95% interval of the ceiling runs from 0.174 to no limit at all. Before you use this curve for a GPU budget, please check that it has clearly bent.

## 6. Where does the gain of the event model come from? (article Sections 2 to 5)

```bash
python examples/part4_events.py
```

With fresh lists, the event model reaches an MRR of 0.154, and item-to-item filtering has 0.113. All of the gain comes from next episodes, which are 7.0% of the plays: the event model scores 0.881 there, compared with 0.123. On all other plays it scores 0.100, compared with 0.112. A rule that puts the next episode first scores 0.168 overall.

The same script removes one ingredient at a time (outcomes, request features, metadata, event weights, genre target). The MRR stays between 0.151 and 0.158, and two seeds of the full model give 0.154 and 0.156. At this size, I cannot tell these design choices apart. Order does matter: if the past is shuffled, the MRR falls from 0.137 to 0.098.

## 7. Things to try

(1) Add an event to `toy.TOBY_WEEK` in which Toby watches 5 minutes of Docu B between the two sittings of Mystery A. How many tokens do you get?

(2) Run `part4_cache_age.py` after changing `horizon` for the 12-hour half-life. Does a shorter window close the gap to the next-title objective?
