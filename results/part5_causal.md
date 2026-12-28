# Part 5: causal share of recommendation clicks, simulated logs

| estimate | mean over 20 logs | lowest | highest |
|---|---|---|---|
| truth | 0.250 | 0.249 | 0.251 |
| shocks, direct traffic to the recommended product unchanged | 0.250 | 0.244 | 0.256 |
| shocks, no filter | 0.623 | 0.569 | 0.660 |

# Decomposition of the gap, simulated members

| part | share of the gap |
|---|---|
| selection | 0.571 |
| exposure | 0.138 |
| targeting | 0.291 |

# Holdout without personalization, simulated log

A dashboard credits 24.1 plays per member to the personalized home page, and 22.2 to a home page of popular titles. Personalization itself added 2.8 plays per member.

| outcome | personalized | popular titles only | difference | 95% interval |
|---|---|---|---|---|
| plays per member | 33.13 | 30.28 | 2.85 | +0.94 to +4.76 |
| finished plays per member | 14.72 | 11.24 | 3.48 | +2.63 to +4.34 |
