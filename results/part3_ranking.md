# Part 3: ranking 20 titles per request

| ranker | NDCG@10, logged slates | NDCG@10, random slates | 95% interval |
|---|---|---|---|
| random order | 0.225 | 0.239 | 0.220 to 0.260 |
| order that Heron showed | 0.594 | 0.528 | 0.507 to 0.549 |
| popularity, last 7 days | 0.312 | 0.351 | 0.329 to 0.375 |
| two-tower similarity | 0.381 | 0.412 | 0.389 to 0.434 |
| LambdaRank, request groups | 0.488 | 0.469 | 0.444 to 0.493 |
| classifier, pooled rows | 0.485 | 0.460 | 0.438 to 0.482 |
| LambdaRank + logged position | 0.487 | 0.463 | 0.439 to 0.486 |

LambdaRank minus classifier on random slates: +0.009 (95% interval -0.004 to +0.020, 717 requests with a play).

Heron's own order looks strong on both columns. On random slates it has no information, so its score there is position bias alone: members play what sits at the top. This is why the logged order must never be used as evidence that the old ranker was good, and why a small share of random slates is worth its cost.

## Calibration of the LambdaRank score

| score group | raw score | calibrated | observed play rate |
|---|---|---|---|
| 1 of 5 | -2.045 | 0.008 | 0.008 |
| 2 of 5 | -1.195 | 0.018 | 0.019 |
| 3 of 5 | -0.673 | 0.030 | 0.033 |
| 4 of 5 | -0.290 | 0.047 | 0.051 |
| 5 of 5 | 0.340 | 0.107 | 0.104 |
