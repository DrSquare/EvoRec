# Part 4: MRR of the next new title by cache age

Simulated logs: 3. Each one has its own members, titles, and model seed. Models are trained on days 0 to 34, and all ages are scored on the same plays from day 37 on. 95% intervals resample members.

| model | 0 h | 6 h | 12 h | 24 h | 48 h |
|---|---|---|---|---|---|
| item-to-item | 0.116 (0.113 to 0.119) | 0.115 (0.111 to 0.118) | 0.114 (0.111 to 0.117) | 0.111 (0.108 to 0.114) | 0.106 (0.103 to 0.109) |
| item-to-item + next episode (rule) | 0.177 (0.172 to 0.182) | 0.164 (0.159 to 0.168) | 0.159 (0.154 to 0.163) | 0.135 (0.131 to 0.139) | 0.114 (0.110 to 0.117) |
| next title only | 0.167 (0.162 to 0.171) | 0.156 (0.151 to 0.160) | 0.150 (0.146 to 0.155) | 0.128 (0.124 to 0.131) | 0.109 (0.106 to 0.112) |
| half-life 12 h | 0.154 (0.149 to 0.158) | 0.145 (0.141 to 0.149) | 0.141 (0.137 to 0.145) | 0.123 (0.120 to 0.126) | 0.107 (0.104 to 0.110) |
| half-life 48 h | 0.123 (0.119 to 0.126) | 0.119 (0.115 to 0.122) | 0.116 (0.113 to 0.120) | 0.108 (0.105 to 0.111) | 0.099 (0.097 to 0.102) |

## Multi-token minus next title only, paired by play

| objective | cache age | difference in MRR | each world |
|---|---|---|---|
| half-life 12 h | 0 h | -0.0131 (-0.0153 to -0.0112) | -0.0133, -0.0163, -0.0096 |
| half-life 12 h | 6 h | -0.0102 (-0.0123 to -0.0084) | -0.0112, -0.0129, -0.0065 |
| half-life 12 h | 12 h | -0.0096 (-0.0116 to -0.0078) | -0.0105, -0.0117, -0.0063 |
| half-life 12 h | 24 h | -0.0046 (-0.0061 to -0.0030) | -0.0041, -0.0058, -0.0037 |
| half-life 12 h | 48 h | -0.0018 (-0.0034 to -0.0003) | -0.0026, -0.0012, -0.0015 |
| half-life 48 h | 0 h | -0.0441 (-0.0478 to -0.0408) | -0.0391, -0.0534, -0.0398 |
| half-life 48 h | 6 h | -0.0370 (-0.0405 to -0.0340) | -0.0320, -0.0445, -0.0346 |
| half-life 48 h | 12 h | -0.0340 (-0.0373 to -0.0311) | -0.0293, -0.0407, -0.0319 |
| half-life 48 h | 24 h | -0.0198 (-0.0224 to -0.0174) | -0.0151, -0.0253, -0.0191 |
| half-life 48 h | 48 h | -0.0096 (-0.0120 to -0.0073) | -0.0076, -0.0118, -0.0095 |
