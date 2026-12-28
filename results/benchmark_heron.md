# Benchmark, heron

Train on days 0 to 34. One list per member at the cutoff, scored on days 35 to 41. Repeats: 3, each with a new simulated log and model seed.

## Batch lists

| part | model | NDCG@10 | minus item-to-item CF | each repeat | Recall@10 | MRR | coverage | diversity |
|---|---|---|---|---|---|---|---|---|
| 2 | popularity | 0.086 (0.082 to 0.091) | -0.128 (-0.135 to -0.122) | 0.084, 0.108, 0.067 | 0.104 | 0.168 | 0.059 | 0.711 |
| 2 | item-to-item CF | 0.215 (0.209 to 0.220) | +0.000 (+0.000 to +0.000) | 0.212, 0.211, 0.221 | 0.240 | 0.355 | 0.406 | 0.649 |
| 1 | item-to-item + rule | 0.235 (0.229 to 0.241) | +0.020 (+0.018 to +0.023) | 0.227, 0.239, 0.239 | 0.252 | 0.396 | 0.482 | 0.655 |
| 2 | implicit MF | 0.214 (0.208 to 0.220) | -0.001 (-0.004 to +0.003) | 0.206, 0.210, 0.227 | 0.239 | 0.360 | 0.397 | 0.706 |
| 2 | BPR | 0.210 (0.205 to 0.216) | -0.005 (-0.008 to -0.001) | 0.209, 0.206, 0.215 | 0.238 | 0.349 | 0.409 | 0.694 |
| 3 | two-tower | 0.202 (0.196 to 0.208) | -0.013 (-0.017 to -0.009) | 0.189, 0.206, 0.210 | 0.230 | 0.340 | 0.460 | 0.658 |
| 4 | event model | 0.216 (0.210 to 0.221) | +0.001 (-0.005 to +0.007) | 0.204, 0.224, 0.219 | 0.229 | 0.379 | 0.592 | 0.679 |
| 4 | semantic IDs | 0.190 (0.184 to 0.196) | -0.025 (-0.030 to -0.019) | 0.177, 0.197, 0.197 | 0.216 | 0.320 | 0.513 | 0.650 |
| 5 | LLM-style ranker | 0.189 (0.184 to 0.194) | -0.026 (-0.031 to -0.020) | 0.178, 0.204, 0.185 | 0.215 | 0.323 | 0.539 | 0.705 |

## Fresh lists

MRR of the next new title when the list is computed at the request. 8.3% of these plays are the next episode of the previous title. The rule puts that episode first and is otherwise item-to-item CF. MF and BPR keep the member vector from the cutoff.

| model | MRR, all plays | next episodes | other plays | difference to the rule | difference on each log |
|---|---|---|---|---|---|
| popularity | 0.048 (0.046 to 0.050) | 0.030 | 0.049 | -0.132 (-0.136 to -0.128) | -0.123, -0.136, -0.138 |
| item-to-item CF | 0.117 (0.114 to 0.119) | 0.153 | 0.113 | -0.063 (-0.067 to -0.060) | -0.055, -0.081, -0.053 |
| item-to-item + rule | 0.180 (0.176 to 0.184) | 1.000 | 0.106 | +0.000 (+0.000 to +0.000) | +0.000, +0.000, +0.000 |
| implicit MF | 0.113 (0.110 to 0.115) | 0.092 | 0.115 | -0.067 (-0.071 to -0.063) | -0.060, -0.087, -0.054 |
| BPR | 0.109 (0.107 to 0.112) | 0.093 | 0.111 | -0.070 (-0.074 to -0.066) | -0.060, -0.091, -0.059 |
| two-tower | 0.112 (0.109 to 0.115) | 0.204 | 0.103 | -0.068 (-0.072 to -0.064) | -0.063, -0.081, -0.061 |
| event model | 0.171 (0.167 to 0.175) | 0.929 | 0.102 | -0.009 (-0.012 to -0.007) | -0.014, -0.004, -0.010 |
| LLM-style ranker | 0.156 (0.152 to 0.160) | 0.779 | 0.100 | -0.024 (-0.027 to -0.021) | -0.024, -0.022, -0.025 |

## Recall@10 by cohort, batch lists

| model | existing member, existing title | existing member, new title | new member, existing title | new member, new title |
|---|---|---|---|---|
| popularity | 0.094 | 0.000 | 0.127 | 0.000 |
| item-to-item CF | 0.232 | 0.000 | 0.013 | 0.000 |
| item-to-item + rule | 0.240 | 0.000 | 0.013 | 0.000 |
| implicit MF | 0.233 | 0.000 | 0.013 | 0.000 |
| BPR | 0.230 | 0.000 | 0.122 | 0.000 |
| two-tower | 0.211 | 0.138 | 0.090 | 0.000 |
| event model | 0.205 | 0.157 | 0.090 | 0.000 |
| semantic IDs | 0.197 | 0.021 | 0.085 | 0.000 |
| LLM-style ranker | 0.192 | 0.099 | 0.111 | 0.000 |

Held-out plays per cell: existing member, existing title 32,722, existing member, new title 756, new member, existing title 378, new member, new title 7.
