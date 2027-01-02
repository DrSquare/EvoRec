# Part 2: collaborative filtering

## Binary events: sum versus normalized average

| score | std of nonzero scores | NDCG@10 |
|---|---|---|
| plain sum | 1.451 | 0.212 |
| normalized | 0.000 | 0.010 |

## Leakage in a title average (AUC for finishing a play)

| full-log average | as of request |
|---|---|
| 0.743 | 0.681 |

## Random split versus temporal split, same item-to-item model

| held out | NDCG@10 | Recall@10 | MRR |
|---|---|---|---|
| random rows | 0.338 | 0.335 | 0.547 |
| last week | 0.212 | 0.238 | 0.359 |
