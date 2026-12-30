# Part 6: one generative model for search and recommendation (simulated)

## Shared IDs versus unique IDs (search only, AR decoding)

| world | tokenizer | unique IDs | listings that share an ID with another product | products split across IDs | shared-prefix bits | OneDCG@10 | purchase Recall@10 |
|---|---|---|---|---|---|---|---|
| 0 | RQ-KMeans, 3 x 16 | 23.8% | 58.8% | 2.2% | 6.538 | 0.340 (0.332 to 0.347) | 0.630 |
| 0 | RQ-KMeans, 3 x 32 | 36.5% | 8.5% | 2.6% | 6.448 | 0.390 (0.382 to 0.398) | 0.843 |
| 0 | RQ-KMeans, 3 x 32, plus a counter digit | 100.0% | 0.0% | 100.0% | 6.448 | 0.443 (0.432 to 0.454) | 0.853 |

## One product per ID versus joint probability (recommendation Recall@50)

| world | one product per ID | joint probability | difference |
|---|---|---|---|
| 0 | 0.188 | 0.183 | -0.005 (-0.028 to +0.019) |

## Raw histories versus compression plus discovery streams

| world | Recall@50, raw histories | Recall@50, compressed + discovery | discovery Recall@50, raw | discovery Recall@50, compressed + discovery | discovery difference |
|---|---|---|---|---|---|
| 0 | 0.176 | 0.183 | 0.125 | 0.125 | +0.000 (-0.020 to +0.023) |

## Decoding (search)

| world | arm | beam | passes | OneDCG@10 | vs autoregressive | purchase Recall@10 | median ms (CPU) |
|---|---|---|---|---|---|---|---|
| 0 | autoregressive | 20 | 3 | 0.377 |  | 0.840 | 3.092 |
| 0 | multi-token | 20 | 1 | 0.381 | +0.004 (+0.000 to +0.008) | 0.828 | 0.928 |
| 0 | multi-token, wider beam | 50 | 1 | 0.382 | +0.004 (+0.000 to +0.008) | 0.828 | 1.099 |
| 0 | multi-token + re-scoring | 50 | 2 | 0.377 | +0.000 (+0.000 to +0.000) | 0.840 | 2.642 |

## Incremental pool recall, 50 candidates per generator

| generator | recall alone | incremental pool recall (points) | pool recall | world |
|---|---|---|---|---|
| SID generator | 0.183 | 3.483 | 0.576 | 0 |
| recent engagement | 0.364 | 14.133 | 0.576 | 0 |
| item-to-item | 0.205 | 3.417 | 0.576 | 0 |
| popular in market | 0.202 | 8.933 | 0.576 | 0 |
