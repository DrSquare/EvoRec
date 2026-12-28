# Part 4: generative retrieval on the Heron test week

| model | NDCG@10 | 95% interval | Recall@10, new titles |
|---|---|---|---|
| item-to-item | 0.212 | 0.202 to 0.223 | 0.000 |
| generative retrieval, last digit as learned | 0.180 | 0.172 to 0.190 | 0.000 |
| generative retrieval, last digit shared | 0.177 | 0.168 to 0.186 | 0.032 |

Invalid IDs in the top 10: 0.04% with free beam search, 0.00% when limited to real codes.

| top 5 chosen by | played | finished |
|---|---|---|
| likelihood only | 0.128 | 0.089 |
| reward model | 0.127 | 0.092 |
