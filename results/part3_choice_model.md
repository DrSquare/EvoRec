# Part 3: logit estimates from sampled alternatives

| negatives | beta 1 | beta 2 | beta 3 |
|---|---|---|---|
| uniform, no correction needed | +0.99 (0.01) | -0.51 (0.01) | +0.80 (0.01) |
| by popularity, no correction | +0.99 (0.01) | -0.51 (0.01) | +0.01 (0.01) |
| by popularity, minus log q | +1.00 (0.01) | -0.51 (0.01) | +0.81 (0.01) |
| truth | +1.00 | -0.50 | +0.80 |

## Repeated titles in a batch of 512, 1,000 titles

| copies of the chosen title | beta 1 | beta 2 |
|---|---|---|
| kept | 0.998 | 1.500 |
| masked | 1.028 | 1.523 |
| truth | 1.000 | 1.500 |

## A near-copy of The Night Listener, at T = 0.5

| title | before | with the near-copy | change |
|---|---|---|---|
| The Night Listener | 55.7% | 35.8% | -35.8% |
| Harbor Lights | 30.6% | 19.6% | -35.8% |
| Just My Luck | 13.7% | 8.8% | -35.8% |
| near-copy of The Night Listener |  | 35.8% |  |

## The recommendation bonus, 8,000 simulated choices

| model | appeal, 3 promoted titles | appeal, 9 other titles | bonus |
|---|---|---|---|
| truth | -3.89 | -4.02 | +1.10 |
| without the bonus | -2.87 | -3.86 |  |
| with the bonus | -3.96 | -4.05 | +1.16 |
