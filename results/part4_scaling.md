# Part 4: model size and the output layer

| width | parameters | MRR | 95% interval |
|---|---|---|---|
| 8 | 12,977 | 0.075 | 0.071 to 0.079 |
| 16 | 27,833 | 0.111 | 0.107 to 0.116 |
| 32 | 66,761 | 0.145 | 0.139 to 0.151 |
| 64 | 181,481 | 0.154 | 0.148 to 0.161 |
| 128 | 558,377 | 0.153 | 0.146 to 0.159 |

| fitted on | ceiling | 95% interval | draws with a finite ceiling |
|---|---|---|---|
| smallest three sizes | 0.277 | 0.174 to no limit | 91% |
| smallest four sizes | 0.171 | 0.159 to 0.193 | 100% |
| all five sizes | 0.159 | 0.153 to 0.166 | 100% |

Until the curve has clearly bent, the data say little about the ceiling: the interval is wide, and some draws have no finite ceiling at all. The interval covers the noise in each MRR and not the choice of curve or the variation between training seeds.

| output layer | ms per batch | item table, MB |
|---|---|---|
| full softmax | 12,144.1 | 512.0 |
| sampled softmax, 4,096 negatives | 35.1 | 512.0 |
| sampled softmax + projection to 64 | 5.8 | 128.0 |
