# Part 6: one model for search and recommendation, a Shopify case study

Article: Part 6 (forthcoming). Code: [`sid_llm.py`](../src/evorec/sid_llm.py) and [`data/market.py`](../src/evorec/data/market.py). Example: [`part6_generative_discovery.py`](../examples/part6_generative_discovery.py), about 40 minutes.

Part 6 reads Shopify's report on SID-LLM (Kangaspunta et al., 2026). A video service has no carts and no near-duplicate products, so this part leaves Heron and uses a simulated marketplace. Most of the code is a set of small tools, and the blocks below run each of them on a few rows. I think that these tools are more useful to you than the model itself, because you can apply them to your own logs.

## 1. Semantic IDs with residual k-means (article Section 3)

The small marketplace below has 80 products, and several merchants list each of them. `rq_kmeans` turns the embedding of a listing into three codes.

```python
from evorec.data.market import MarketConfig, simulate_market
from evorec.sid_llm import add_counter, id_purity, rq_kmeans, uniqueness

market = simulate_market(MarketConfig(n_concepts=80, n_buyers=120, n_merchants=20, seed=1))
product = market.products["concept"].to_numpy()
print(f"{len(product)} listings of {product.max() + 1} products")
for size in (4, 16):
    codes = rq_kmeans(market.embeddings, n_levels=3, n_codes=size)
    merged = id_purity(codes, product)["merged"]
    print(f"{size:2d} codes per level: unique {uniqueness(codes):.0%}, merged {merged:.0%}")
print(f"with a counter digit: unique {uniqueness(add_counter(codes)):.0%}")
```

```text
203 listings of 80 products
 4 codes per level: unique 9%, merged 99%
16 codes per level: unique 38%, merged 7%
with a counter digit: unique 100%
```

"Unique" is the share of listings with an ID of their own. "Merged" is the share of listings whose ID also covers a different product. The two can move apart. An ID that groups near-duplicate boots from five merchants is not unique, and it loses nothing that Toby would notice. An ID that groups boots and lamps is a problem.

## 2. From an ID to a product (article Section 3, Figure 3)

The ID (12, 47, 8) has a probability of 0.30 and covers three pairs of boots. The ID (12, 63, 5) has a probability of 0.10 and covers one pair.

```python
import numpy as np
from evorec import toy
from evorec.sid_llm import SIDIndex, resolve_joint, resolve_top_quality

sids = list(toy.BOOT_IDS)
probability = [p for p, _ in toy.BOOT_IDS.values()]
codes = np.array([sid for sid, (_, shares) in toy.BOOT_IDS.items() for _ in shares])
popularity = np.array([s for _, shares in toy.BOOT_IDS.values() for s in shares])
index = SIDIndex(codes, sold_in=np.ones((4, 1), bool))  # four products, one market

one_each = resolve_top_quality(sids, index, 0, quality=popularity, k=4)
joint = resolve_joint(sids, np.log(probability), index, 0, popularity, k=4)
print("one product per ID:", [f"Boots {i + 1}" for i in one_each])
print("joint probability: ", [f"Boots {i + 1}" for i in joint])
```

```text
one product per ID: ['Boots 1', 'Boots 4']
joint probability:  ['Boots 1', 'Boots 4', 'Boots 2', 'Boots 3']
```

Boots 4 is the single pair. It lands between the first and the second boots of the confident ID, and Boots 2 and 3 stay in the list. The rule needs no retraining and no tuning parameter.

## 3. What stays in Toby's history (article Section 4)

```python
from evorec.sid_llm import compress_history

action = {"click": 0, "cart": 1, "purchase": 2}
keep = compress_history(
    [days for _, _, days in toy.TOBY_SHOPPING], [action[a] for _, a, _ in toy.TOBY_SHOPPING]
)
for (name, what, days), kept in zip(toy.TOBY_SHOPPING, keep):
    print(f"{name:22s}{what:10s}{days:4d} days ago  {'kept' if kept else 'dropped'}")
```

```text
rain jacket           purchase   120 days ago  kept
backpack              cart        60 days ago  kept
trail socks           click       40 days ago  dropped
first pair of boots   click        1 days ago  kept
second pair of boots  click        1 days ago  kept
```

Clicks count for 30 days, carts for 90 days, and purchases forever. The jacket from 120 days ago stays, because Toby bought it.

## 4. Share of tokens versus share of the loss (article Section 4, Figure 4)

Only the completion of an example carries the loss. Suppose that a search example has a long query and profile (60 tokens) and predicts one product (3 codes), and that a recommendation example predicts ten products after a short prompt.

```python
from evorec.sid_llm import token_shares

print(token_shares(["search", "recommendation"], [60, 5], [3, 30]).map("{:.0%}".format))
```

```text
               share of tokens share of loss
stream
search                     64%            9%
recommendation             36%           91%
```

With 64% of the tokens, this looks like a search model. With 9% of the loss, it is mostly trained as a recommender. Shopify's mix has the same shape (41.4% of the tokens and 7.2% of the loss tokens for search).

## 5. What does one more generator add? (article Section 7)

"Incremental pool recall" removes one generator from the pool and counts the purchases that disappear.

```python
from evorec.sid_llm import incremental_pool_recall

bought = [{1, 2}, {3, 4}]  # next-week purchases of two buyers
pool = {
    "recent engagement": [[1, 9], [3, 8]],
    "item-to-item": [[1, 2], [3, 7]],
    "generator": [[1, 5], [4, 6]],
}
report = incremental_pool_recall(pool, bought).round(2)
print(report.iloc[:, :3].to_string(index=False))
```

```text
        generator  recall alone  incremental pool recall (points)
recent engagement          0.50                               0.0
     item-to-item          0.75                              25.0
        generator          0.50                              25.0
```

Recent engagement and the generator have the same recall alone (0.50). Recent engagement adds nothing to the pool, because the others already find its products, and the generator adds 25 points. This is the reason that Shopify reports the second number.

## 6. The full example

```bash
python examples/part6_generative_discovery.py
```

The script simulates 2,419 listings from 150 merchants and 2,500 buyers, trains a small generator for search and recommendation, and compares the choices that the article discusses. Three of them did not reproduce Shopify's gains at this scale: the joint rule, the discovery streams, and fewer unique IDs. Two agree with the report in direction: merging different products hurts search, and writing all three codes at once is faster (a median of 1.0 ms instead of 2.7 ms). [`findings.md`](findings.md#7-one-model-for-search-and-recommendation-part-6) has the numbers and the likely reasons.

What is missing? The LLM judge, GRPO, the distillation from task experts, and the catalog index on the GPU are not implemented. [`article_map.md`](article_map.md#what-is-not-covered) has the full list.

## 7. Things to try

(1) In Section 2, set the probability of (12, 63, 5) to 0.20. Where does the single pair land now?

(2) In Section 5, add product 4 to the second list of item-to-item. What happens to the value of the generator?
