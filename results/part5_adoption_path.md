# Part 5: the event model as one feature in an existing ranker

Simulated logs: 3.

| ranker | NDCG@10, random slates | gain, random slates | NDCG@10, logged slates | gain, logged slates |
|---|---|---|---|---|
| event model alone | 0.449 | -0.029 (-0.040 to -0.017) | 0.463 | -0.027 (-0.031 to -0.023) |
| existing ranker | 0.477 | +0.000 (+0.000 to +0.000) | 0.491 | +0.000 (+0.000 to +0.000) |
| existing ranker + item-to-item score | 0.482 | +0.005 (-0.001 to +0.011) | 0.491 | +0.000 (-0.002 to +0.002) |
| existing ranker + event score | 0.490 | +0.013 (+0.005 to +0.021) | 0.503 | +0.012 (+0.010 to +0.015) |
| existing ranker + both | 0.490 | +0.013 (+0.005 to +0.021) | 0.503 | +0.013 (+0.010 to +0.015) |

The item-to-item score reads the same fresh history as the event score, so it is the fair control: the existing features contain a similarity that is fixed at day 21. What the event score adds on top of it, random slates: +0.008 (+0.001 to +0.016). Gain of the event score alone on each log, random slates: +0.011, +0.021, +0.007.

## Latency, one request at a time

| model | p50, ms | p95, ms | CPU seconds per 1,000 requests |
|---|---|---|---|
| item-to-item + next episode (rule) | 1.11 | 1.29 | 1.11 |
| two-tower, stored index, exact search | 0.41 | 0.53 | 0.85 |
| event model, full catalog | 1.70 | 2.04 | 3.33 |
