# Part 5: LLM-based ranking, metrics, and causal impact

Article: Part 5 (forthcoming). Code: [`llm_ranker.py`](../src/evorec/llm_ranker.py), [`metrics.py`](../src/evorec/metrics.py), [`causal.py`](../src/evorec/causal.py), and [`benchmark.py`](../src/evorec/benchmark.py). Examples: [`part5_metrics.py`](../examples/part5_metrics.py) (1 minute), [`part5_causal.py`](../examples/part5_causal.py) (20 seconds), [`part5_adoption_path.py`](../examples/part5_adoption_path.py) (3 minutes for one simulated log), [`part5_llm_ranker.py`](../examples/part5_llm_ranker.py) (14 minutes), and [`part5_pretrained_llm.py`](../examples/part5_pretrained_llm.py) (needs a model from Hugging Face).

Part 5 asks two questions: how do we compare two recommenders, and would the plays have happened anyway? Both can be answered on small examples, so this guide starts there and ends with the LLM-style ranker.

## 1. Metrics by hand (article Section 4, Figure 3)

Toby enjoyed 20 titles in the held-out month. Heron recommends 10, and 6 of them are among the 20. Lists A and B both contain two hits in five slots, at different positions.

```python
from evorec.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

enjoyed, shown = list(range(20)), [0, 1, 2, 3, 4, 5, 90, 91, 92, 93]
print(f"Precision@10 {precision_at_k(shown, enjoyed, 10):.2f}")
print(f"Recall@10    {recall_at_k(shown, enjoyed, 10):.2f}")

hits = [1, 2]
for name, ranked in (("A", [1, 2, 7, 8, 9]), ("B", [7, 8, 9, 1, 2])):
    print(
        f"list {name}: Precision@5 {precision_at_k(ranked, hits, 5):.2f}, "
        f"NDCG@5 {ndcg_at_k(ranked, hits, 5):.2f}, MRR {reciprocal_rank(ranked, hits):.2f}"
    )
```

```text
Precision@10 0.60
Recall@10    0.30
list A: Precision@5 0.40, NDCG@5 1.00, MRR 1.00
list B: Precision@5 0.40, NDCG@5 0.50, MRR 0.25
```

## 2. Sampled metrics can reverse the order (article Section 4)

To save time, many evaluations rank the true title against 100 random titles instead of the full catalog. The example below follows the warning of Krichene and Rendle (2020). Recommender "steady" always ranks the true title at position 300 of 100,000. Recommender "sharp" puts it first in 1 of 10 requests and at a random position otherwise.

```python
import numpy as np

rng = np.random.default_rng(0)
n, requests = 100_000, 5_000
steady = np.full(requests, 300)
sharp = np.where(rng.random(requests) < 0.1, 1, rng.integers(1, n + 1, requests))
for name, rank in (("steady", steady), ("sharp", sharp)):
    sampled = 1 + rng.binomial(100, (rank - 1) / (n - 1))  # rank among 100 random titles
    print(
        f"{name:7s}Recall@10: full {np.mean(rank <= 10):.2f}, sampled {np.mean(sampled <= 10):.2f}"
    )
```

```text
steady Recall@10: full 0.00, sampled 1.00
sharp  Recall@10: full 0.11, sampled 0.20
```

The full metric prefers "sharp", and the sampled one prefers "steady" by a wide margin. `part5_metrics.py` repeats the comparison for five models on Heron, using `metrics.sampled_rank_of`. Item-to-item filtering has the best Recall@10 on the full catalog (0.259), and the two-tower model has the best one against 100 samples (0.682).

## 3. How many members does the test need? (article Section 5)

```python
from evorec.causal import ab_test, sample_size_two_proportions

need = sample_size_two_proportions(0.040, 0.042)
print(f"members per group: {need:,}")
for n in (20_000, need):
    low, high = ab_test(round(0.040 * n), n, round(0.042 * n), n).ci
    print(f"{n:>8,} per group: +0.2 points, 95% interval {100 * low:+.2f} to {100 * high:+.2f}")
```

```text
members per group: 154,302
  20,000 per group: +0.2 points, 95% interval -0.19 to +0.59
 154,302 per group: +0.2 points, 95% interval +0.06 to +0.34
```

With 20,000 members in each group, the interval includes zero although the observed lift is exactly the one that we hoped for.

## 4. Would it have happened anyway? (article Section 5, Figure 4)

```python
from evorec.causal import decompose_gap, incremental_clicks

caused, anyway = incremental_clicks(1000, causal_share=0.25)
print(
    f"1,000 clicks: {caused:.0f} caused by the recommender, {anyway:.0f} would have happened anyway"
)

# Four members. Heron recommends the title to the first two.
without = np.array([0.30, 0.20, 0.05, 0.05])  # chance of watching it without a recommendation
with_rec = np.array([0.45, 0.35, 0.08, 0.07])  # and with one
gap = decompose_gap(without, with_rec, targeted=np.array([True, True, False, False]))
print({part: f"{share:.0%}" for part, share in gap.shares().items()})
```

```text
1,000 clicks: 250 caused by the recommender, 750 would have happened anyway
{'selection': '40%', 'exposure': '35%', 'targeting': '25%'}
```

`decompose_gap` uses the three parts of Zielnicki et al. (2025): selection, exposure, and targeting. In the Netflix data, they were 51.3%, 6.8%, and 41.9%. Nobody observes both probabilities for one member, so on real data they come from a randomized test or from a choice model.

On the simulated Heron log, `part5_causal.py` compares members with a personalized home page to a holdout group with popular titles only. A dashboard credits 24.1 plays per member to the first page and 22.2 to the second. The total effect of personalization is 2.8 plays per member, with a 95% interval from 0.9 to 4.8.

## 5. One more feature in the existing ranker (article Section 6, steps 2 and 3)

```bash
python examples/part5_adoption_path.py --worlds 3
```

The article recommends adding a sequence model to one existing ranker before rebuilding anything. On slates that Heron ordered at random, three simulated logs give the numbers below (from [`results/part5_adoption_path.md`](../results/part5_adoption_path.md)).

| ranker | NDCG@10 | gain | 95% interval |
|---|---|---|---|
| event model alone | 0.449 | −0.028 | −0.040 to −0.016 |
| existing ranker | 0.477 | | |
| existing ranker + item-to-item score | 0.482 | +0.006 | −0.000 to +0.012 |
| existing ranker + event score | 0.490 | +0.013 | +0.006 to +0.022 |

The event model is worse than the existing ranker and still useful to it. The item-to-item row is the control: it reads the same fresh history with a method from 2003, and it adds about half as much. The script then measures the p50 and p95 latency of each model, which is step 3 of the path.

## 6. An LLM-style ranker (article Section 1, Figure 1)

`llm_ranker.Verbalizer` writes the history of a member as words, within a budget. A causal language model reads the prompt once, and a head scores the whole catalog. This is the two-tower score of Part 3 with a larger user tower.

```python
from evorec.data.heron import HeronConfig, simulate
from evorec.data.interactions import from_heron
from evorec.llm_ranker import Verbalizer

data = from_heron(simulate(HeronConfig(n_users=50, n_items=80, n_days=21, seed=1)))
rows = data.histories()[0][-3:]
prompt = Verbalizer(data.items).prompt(data, rows, as_of=data.end[rows[-1]] + 20, budget=60)
print(" ".join(prompt))
```

```text
wed late first-visit <rank> finished comedy workplace crimson winter thu noon next-day <rank> finished comedy workplace crimson harbor sun late days-later <rank> tried comedy standup mon evening next-day <rank>
```

The last word is the marker where the model is asked for a title. Running `part5_llm_ranker.py` takes 14 minutes and shows two things. (1) The prompt can be cut from 160 to 40 words without a loss (an MRR of 0.142 and 0.141), and at 20 words it falls to 0.115. This matches the direction of the GenRec result on trimming prompts. (2) Phase 1, which reads Heron text before the ranking step, does not help here (0.142 with it and 0.144 without it). Please note that the model has about 0.1M parameters and no outside knowledge, so this says little about an LLM.

## 7. Things to try

(1) In Section 3, change the treatment share from 0.042 to 0.041. The lift is half as large, and the group has to be about four times larger.

(2) Use `causal.causal_share_from_shocks` without its filter on direct traffic (see `part5_causal.py`). The estimate rises from 0.25 to 0.62. Which assumption broke?
