# Part 3: two-tower variants on the Heron test week

| two-tower model | NDCG@10 | 95% interval | Recall@10, new titles | novelty (bits) |
|---|---|---|---|---|
| IDs only (collaborative) | 0.192 | 0.183 to 0.202 | 0.000 | 8.412 |
| metadata only (content) | 0.172 | 0.163 to 0.182 | 0.113 | 9.016 |
| both (hybrid) | 0.189 | 0.180 to 0.199 | 0.116 | 8.859 |
| hybrid, logQ estimated from the stream | 0.150 | 0.141 to 0.159 | 0.065 | 9.203 |
| hybrid, copies of the positive masked | 0.188 | 0.179 to 0.198 | 0.119 | 8.878 |
| hybrid, no logQ in training | 0.060 | 0.054 to 0.066 | 0.030 | 11.532 |
| hybrid, no logQ in training, added back at serving | 0.200 | 0.190 to 0.210 | 0.000 | 8.325 |
| hybrid, logQ in training and subtracted again at serving | 0.015 | 0.012 to 0.018 | 0.561 | 15.748 |
| hybrid, title index from an older training | 0.004 | 0.003 to 0.005 | 0.000 | 11.329 |
