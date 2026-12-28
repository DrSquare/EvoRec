# Part 3: ranking 20 titles per request

| ranker | NDCG@10, logged slates | NDCG@10, random slates | 95% interval |
|---|---|---|---|
| random order | 0.225 | 0.239 | 0.220 to 0.260 |
| order that Heron showed | 0.594 | 0.528 | 0.507 to 0.549 |
| popularity, last 7 days | 0.312 | 0.351 | 0.329 to 0.375 |
| two-tower similarity | 0.381 | 0.412 | 0.389 to 0.434 |
| LambdaRank, request groups | 0.488 | 0.467 | 0.443 to 0.489 |
| classifier, pooled rows | 0.487 | 0.456 | 0.433 to 0.479 |
| LambdaRank + logged position | 0.487 | 0.461 | 0.438 to 0.484 |

LambdaRank minus classifier on random slates: +0.010 (95% interval -0.002 to +0.022, 717 requests with a play).

Heron's own order looks strong on both columns. On random slates it has no information, so its score there is position bias alone: members play what sits at the top. This is why the logged order must never be used as evidence that the old ranker was good, and why a small share of random slates is worth its cost.

## Calibration of the LambdaRank score

| score group | raw score | calibrated | observed play rate |
|---|---|---|---|
| 1 of 5 | -1.938 | 0.007 | 0.009 |
| 2 of 5 | -1.123 | 0.018 | 0.018 |
| 3 of 5 | -0.625 | 0.031 | 0.033 |
| 4 of 5 | -0.262 | 0.048 | 0.050 |
| 5 of 5 | 0.341 | 0.106 | 0.105 |
