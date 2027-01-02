# Part 3: Recall@10 in four cohort cells

| cell | targets | popularity | item-to-item | two-tower, hybrid |
|---|---|---|---|---|
| existing member, existing title | 10,858 | 0.094 | 0.226 | 0.197 |
| existing member, new title | 371 | 0.000 | 0.000 | 0.116 |
| new member, existing title | 156 | 0.128 | 0.013 | 0.071 |
| new member, new title | 6 | 0.000 | 0.000 | 0.000 |

# Exploration

| policy | plays per 5,000 shows | regret | best title shown most |
|---|---|---|---|
| greedy | 574 | 76 | 49% |
| epsilon | 597 | 53 | 82% |
| thompson | 639 | 10 | 99% |
