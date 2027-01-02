# Part 5: the event model as one feature in an existing ranker

Simulated logs: 3.

| ranker | NDCG@10, random slates | gain, random slates | NDCG@10, logged slates | gain, logged slates |
|---|---|---|---|---|
| event model alone | 0.449 | -0.028 (-0.040 to -0.016) | 0.463 | -0.026 (-0.029 to -0.022) |
| existing ranker | 0.477 | +0.000 (+0.000 to +0.000) | 0.489 | +0.000 (+0.000 to +0.000) |
| existing ranker + item-to-item score | 0.482 | +0.006 (-0.000 to +0.012) | 0.488 | -0.001 (-0.003 to +0.001) |
| existing ranker + event score | 0.490 | +0.013 (+0.006 to +0.022) | 0.500 | +0.011 (+0.008 to +0.013) |
| existing ranker + both | 0.495 | +0.019 (+0.011 to +0.027) | 0.501 | +0.012 (+0.010 to +0.015) |

The item-to-item score reads the same fresh history as the event score, so it is the fair control: the existing features contain a similarity that is fixed at day 21. What the event score adds on top of it, random slates: +0.013 (+0.005 to +0.021). Gain of the event score alone on each log, random slates: +0.011, +0.021, +0.008.

## Latency, one request at a time

| model | p50, ms | p95, ms | CPU seconds per 1,000 requests |
|---|---|---|---|
| item-to-item + next episode (rule) | 2.06 | 3.46 | 2.34 |
| two-tower, stored index, exact search | 0.78 | 1.53 | 1.30 |
| event model, full catalog | 3.11 | 3.94 | 5.00 |
