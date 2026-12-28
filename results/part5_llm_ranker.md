# Part 5: LLM-style ranker on the Heron test week (fresh lists)

| Phase 1 (Heron text) | members with Phase 2 labels | MRR, all plays | next episodes | other plays |
|---|---|---|---|---|
| yes | 100% | 0.142 (0.136 to 0.148) | 0.684 | 0.101 |
| no | 100% | 0.144 (0.138 to 0.150) | 0.724 | 0.100 |
| yes | 10% | 0.064 (0.060 to 0.067) | 0.109 | 0.061 |
| no | 10% | 0.063 (0.060 to 0.066) | 0.083 | 0.062 |

## Prompt length at serving time

| words in prompt | MRR, all plays | next episodes | other plays | ms per member |
|---|---|---|---|---|
| 160 | 0.142 (0.136 to 0.148) | 0.684 | 0.101 | 0.626 |
| 80 | 0.144 (0.138 to 0.150) | 0.692 | 0.103 | 0.297 |
| 40 | 0.141 (0.136 to 0.147) | 0.705 | 0.099 | 0.204 |
| 20 | 0.115 (0.110 to 0.120) | 0.510 | 0.085 | 0.129 |
