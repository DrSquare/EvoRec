# Part 5: full and sampled metrics

## Constructed example

| recommender | Recall@10, full | Recall@10, 100 negatives | MRR, full | MRR, 100 negatives |
|---|---|---|---|---|
| steady | 0.000 | 0.999 | 0.003 | 0.315 |
| sharp | 0.100 | 0.100 | 0.050 | 0.117 |

## Models on the Heron test week

| model | Recall@10, full | Recall@10, 100 negatives | MRR, full | MRR, 100 negatives |
|---|---|---|---|---|
| popularity | 0.118 | 0.417 | 0.050 | 0.199 |
| item-to-item | 0.259 | 0.659 | 0.121 | 0.351 |
| implicit MF | 0.250 | 0.666 | 0.119 | 0.350 |
| BPR | 0.256 | 0.680 | 0.118 | 0.355 |
| two-tower | 0.244 | 0.682 | 0.112 | 0.351 |

## Beyond relevance

| model | NDCG@10 | diversity | novelty (bits) | catalog coverage |
|---|---|---|---|---|
| popularity | 0.084 | 0.823 | 7.100 | 0.066 |
| item-to-item | 0.212 | 0.685 | 8.110 | 0.380 |
| implicit MF | 0.206 | 0.735 | 8.138 | 0.366 |
| BPR | 0.209 | 0.719 | 8.172 | 0.396 |
| two-tower | 0.189 | 0.674 | 8.859 | 0.465 |
