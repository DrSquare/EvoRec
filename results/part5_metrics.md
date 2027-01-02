# Part 5: full and sampled metrics

## Constructed example

| recommender | Recall@10, full | Recall@10, 100 negatives | MRR, full | MRR, 100 negatives |
|---|---|---|---|---|
| steady | 0.000 | 0.999 | 0.003 | 0.315 |
| sharp | 0.100 | 0.100 | 0.050 | 0.117 |

## Models on the Heron test week

| model | Recall@10, full | Recall@10, 100 negatives | MRR, full | MRR, 100 negatives |
|---|---|---|---|---|
| popularity | 0.118 | 0.440 | 0.050 | 0.211 |
| item-to-item | 0.259 | 0.680 | 0.121 | 0.370 |
| implicit MF | 0.250 | 0.681 | 0.119 | 0.365 |
| BPR | 0.256 | 0.705 | 0.118 | 0.379 |
| two-tower | 0.244 | 0.696 | 0.112 | 0.361 |

## Beyond relevance

| model | NDCG@10 | diversity | novelty (bits) | catalog coverage |
|---|---|---|---|---|
| popularity | 0.084 | 0.821 | 7.101 | 0.066 |
| item-to-item | 0.212 | 0.684 | 8.138 | 0.385 |
| implicit MF | 0.206 | 0.734 | 8.167 | 0.372 |
| BPR | 0.209 | 0.719 | 8.172 | 0.396 |
| two-tower | 0.189 | 0.674 | 8.859 | 0.465 |
