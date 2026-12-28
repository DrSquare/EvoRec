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
