# Part 4: event model on the Heron test week, fresh lists

| model | MRR, all plays | next episodes | other plays | difference to the rule | Recall@10, new titles |
|---|---|---|---|---|---|
| item-to-item | 0.113 (0.108 to 0.117) | 0.123 | 0.112 | -0.055 (-0.061 to -0.050) | 0.000 |
| item-to-item + next episode (rule) | 0.168 (0.161 to 0.175) | 1.000 | 0.105 | +0.000 (+0.000 to +0.000) | 0.103 |
| event model | 0.154 (0.148 to 0.161) | 0.881 | 0.100 | -0.014 (-0.018 to -0.010) | 0.218 |
| event model, another seed | 0.156 (0.150 to 0.163) | 0.873 | 0.102 | -0.012 (-0.016 to -0.008) | 0.206 |
| event model, no outcomes | 0.151 (0.145 to 0.157) | 0.858 | 0.098 | -0.017 (-0.021 to -0.012) | 0.203 |
| event model, no request features | 0.155 (0.148 to 0.161) | 0.894 | 0.099 | -0.014 (-0.018 to -0.009) | 0.212 |
| event model, IDs only | 0.158 (0.151 to 0.165) | 0.895 | 0.102 | -0.010 (-0.015 to -0.006) | 0.000 |
| event model, equal event weights | 0.156 (0.150 to 0.163) | 0.876 | 0.102 | -0.012 (-0.016 to -0.007) | 0.191 |
| event model, no genre target | 0.155 (0.148 to 0.161) | 0.882 | 0.100 | -0.013 (-0.018 to -0.009) | 0.236 |

10,667 first plays that a member requested in the test week. 7.0% are the next episode of the previous title, and 3.1% are titles without a play in training.

The row with another seed shows how much two trainings of the same model differ. Read smaller differences between the ablations as noise.

## Order of the history, one target per training example

| history | MRR, all plays | next episodes | other plays |
|---|---|---|---|
| true order | 0.137 (0.131 to 0.142) | 0.578 | 0.104 |
| past shuffled | 0.098 (0.094 to 0.103) | 0.120 | 0.097 |

These two models see fewer targets than the ones above, so compare them only with each other.

## MRR by the length of the member's history

| events in training | plays | item-to-item | event model | rule |
|---|---|---|---|---|
| 10 or fewer | 941 | 0.127 | 0.172 | 0.176 |
| 11 to 30 | 3,535 | 0.122 | 0.169 | 0.185 |
| 31 or more | 6,191 | 0.105 | 0.143 | 0.157 |
