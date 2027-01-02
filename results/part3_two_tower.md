# Part 3: two-tower variants on the Heron test week

| two-tower model | NDCG@10 | 95% interval | Recall@10, new titles | novelty (bits) |
|---|---|---|---|---|
| IDs only (collaborative) | 0.192 | 0.182 to 0.202 | 0.000 | 8.419 |
| metadata only (content) | 0.171 | 0.163 to 0.181 | 0.102 | 9.046 |
| both (hybrid) | 0.188 | 0.179 to 0.198 | 0.113 | 8.868 |
| both (hybrid), another seed | 0.201 | 0.191 to 0.211 | 0.086 | 8.589 |
| hybrid, copies of the positive masked | 0.188 | 0.179 to 0.198 | 0.113 | 8.908 |
| hybrid, logQ from the stream, one column per title | 0.195 | 0.185 to 0.204 | 0.067 | 8.589 |
| hybrid, logQ from the stream, all columns kept | 0.151 | 0.142 to 0.160 | 0.065 | 9.210 |
| hybrid, plus 128 uniform negatives per batch | 0.193 | 0.184 to 0.203 | 0.075 | 8.684 |
| hybrid, no logQ in training | 0.060 | 0.054 to 0.067 | 0.024 | 11.527 |
| hybrid, no logQ in training, added back at serving | 0.199 | 0.190 to 0.209 | 0.000 | 8.348 |
| hybrid, logQ in training and subtracted again at serving | 0.015 | 0.012 to 0.018 | 0.561 | 15.748 |
| hybrid, title index from an older training | 0.004 | 0.003 to 0.005 | 0.000 | 11.329 |
