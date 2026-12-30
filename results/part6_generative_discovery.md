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
| 0 | 0.174 | 0.175 | +0.002 (-0.019 to +0.025) |

## Raw histories versus compression plus discovery streams

| world | Recall@50, raw histories | Recall@50, compressed + discovery | discovery Recall@50, raw | discovery Recall@50, compressed + discovery | discovery difference |
|---|---|---|---|---|---|
| 0 | 0.176 | 0.175 | 0.125 | 0.125 | +0.000 (-0.023 to +0.027) |

## Decoding (search)

| world | arm | beam | passes | OneDCG@10 | vs autoregressive | purchase Recall@10 | median ms (CPU) |
|---|---|---|---|---|---|---|---|
| 0 | autoregressive | 20 | 3 | 0.377 |  | 0.838 | 2.672 |
| 0 | multi-token | 20 | 1 | 0.382 | +0.005 (+0.001 to +0.010) | 0.830 | 0.950 |
| 0 | multi-token, wider beam | 50 | 1 | 0.382 | +0.005 (+0.001 to +0.010) | 0.830 | 1.092 |
| 0 | multi-token + re-scoring | 50 | 2 | 0.377 | +0.000 (+0.000 to +0.000) | 0.838 | 2.630 |

## Incremental pool recall, 50 candidates per generator

| generator | recall alone | incremental pool recall (points) | pool recall | world |
|---|---|---|---|---|
| SID generator | 0.175 | 2.883 | 0.570 | 0 |
| recent engagement | 0.364 | 14.433 | 0.570 | 0 |
| item-to-item | 0.205 | 3.617 | 0.570 | 0 |
| popular in market | 0.202 | 8.633 | 0.570 | 0 |
