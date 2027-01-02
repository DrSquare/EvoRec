# Part 2: matrix factorization on 26 ratings

## Predictions for Toby from 200 starts

| solution | starts | loss | Lady in the Water | Just My Luck | The Night Listener |
|---|---|---|---|---|---|
| best | 131 | 4.35 | 3.23 | 2.12 | 3.72 |
| worst | 69 | 4.72 | 2.57 | 3.26 | 2.98 |

## Blanks are unknown, not zero

| blanks are | Lady in the Water | Just My Luck | The Night Listener |
|---|---|---|---|
| unknown | 3.23 | 2.12 | 3.72 |
| zeros | 1.39 | 0.63 | 1.71 |

# A device and genre pair that nobody has tried

| tablet x documentary | minutes per session |
|---|---|
| true average | 36.3 |
| regression with pair dummies | 29.6 |
| factorization machine | 34.8 |
