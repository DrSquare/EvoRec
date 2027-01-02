# Part 2: data, collaborative filtering, and matrix factorization

Article: [Part 2 on Towards AI](https://pub.towardsai.net/recommendation-systems-past-and-future-after-foundation-models-part-2-022798168d97). Code: [`toy.py`](../src/evorec/toy.py), [`cf.py`](../src/evorec/cf.py), [`mf.py`](../src/evorec/mf.py), [`fm.py`](../src/evorec/fm.py), and [`data/splits.py`](../src/evorec/data/splits.py). Examples: [`part2_collaborative_filtering.py`](../examples/part2_collaborative_filtering.py) and [`part2_matrix_factorization.py`](../examples/part2_matrix_factorization.py), about 20 seconds each.

Part 2 uses 26 ratings to pick a film for Toby, and shows three failures that also happen with 100 million ratings. All of them are small enough to check by hand.

## 1. Toby's neighbors (article Section 4, Figure 3)

A similarity travels together with the number of shared titles behind it. This is why `pearson` returns both.

```python
from evorec import toy
from evorec.cf import pearson

toby = toy.RATINGS[toy.TOBY]
for name, ratings in zip(toy.MEMBERS, toy.RATINGS):
    if name != "Toby":
        s = pearson(toby, ratings)
        print(f"{name:8s} similarity {s.value:6.3f}, shared titles {s.support}")
```

```text
Michael  similarity  0.991, shared titles 3
Jay      similarity    nan, shared titles 2
July     similarity  0.893, shared titles 3
Peter    similarity  1.000, shared titles 2
Stephen  similarity -1.000, shared titles 2
```

Peter and Stephen look like Toby's twin and his opposite. Both values rest on 2 shared titles, and with two points a correlation is always +1, −1, or undefined. Jay is the undefined case (`nan`). This is the first failure.

## 2. What should Toby watch tonight? (article Section 4, Step 2)

`user_based_scores` keeps the neighbors with a positive similarity and at least 3 shared titles, and averages their ratings.

```python
import numpy as np
from evorec.cf import user_based_scores

plain, kept = user_based_scores(toy.RATINGS, toy.TOBY)
centered, _ = user_based_scores(toy.RATINGS, toy.TOBY, mean_center=True)
print("neighbors:", ", ".join(toy.MEMBERS[v] for v in kept))
for i in np.argsort(-plain):
    if np.isfinite(plain[i]):
        print(f"{toy.FILMS[i]:20s}{plain[i]:.2f}   mean-centered {centered[i]:.2f}")
```

```text
neighbors: Michael, July
The Night Listener  3.71   mean-centered 3.64
Just My Luck        3.00   mean-centered 2.93
Lady in the Water   2.50   mean-centered 2.67
```

The Night Listener wins with both formulas. The gap between the second and the third title shrinks from 0.50 to 0.26 when each neighbor's average is removed first.

## 3. Averaging ones (article Section 5)

The code block for item-to-item filtering in Section 5 of the article says "sum, not average." `cf.ItemKNN` is the same algorithm with an option to make the mistake.

```python
from scipy.sparse import csr_matrix
from evorec.cf import ItemKNN

plays = csr_matrix(np.array([[1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 1], [1, 0, 0, 1]], float))
for normalize in (False, True):
    model = ItemKNN(shrinkage=0, normalize=normalize).fit_matrix(plays)
    scores = model.score_history(plays[0])[0]
    print("average" if normalize else "sum    ", scores.round(2))
```

```text
sum     [0.67 0.67 1.22 0.82]
average [1. 1. 1. 1.]
```

With the average, every title that has any neighbor scores exactly 1.0, and the order is arbitrary. On the simulated Heron log, this mistake lowers the NDCG@10 from 0.212 to 0.011, and the code runs without an error. This is the second failure.

## 4. Two hundred starts (article Section 6, Figure 4)

```python
from evorec.mf import restarts

fits = restarts(toy.RATINGS, range(200))  # sorted by loss, a few seconds
best, worst = fits[0], fits[-1]
blanks = [i for i in range(6) if np.isnan(toby[i])]
for name, m in (("best", best), ("worst", worst)):
    starts = sum(abs(f.loss - m.loss) < 1e-3 for f in fits)
    top = max(blanks, key=lambda i: m.predict()[toy.TOBY, i])
    print(f"{name:6s}loss {m.loss:.2f} from {starts} starts, top title: {toy.FILMS[top]}")
```

```text
best  loss 4.35 from 131 starts, top title: The Night Listener
worst loss 4.72 from 69 starts, top title: Just My Luck
```

The objective is not convex in the two sets of vectors. In 69 of 200 starts, the algorithm stops at a solution with a 9% higher loss, and Toby gets another film. This is the third failure. In practice, fit from several seeds and keep the lowest loss.

## 5. A pair that nobody has tried (article Section 6, factorization machines)

Nobody in this example has watched a documentary on a tablet. Features 0 to 2 are the devices and features 3 to 6 are the genres, so the pair is `[1, 4]`.

```python
import torch
from evorec.fm import fit_fm, fit_pair_dummies

truth, x, y = toy.fm_pair_example()
regression = fit_pair_dummies(x, y, n_features=7)([[1, 4]])[0]
target = torch.tensor(y - y.mean(), dtype=torch.float32)
fm = fit_fm(torch.tensor(x), target, n_features=7, n_factors=1, epochs=600)
machine = fm(torch.tensor([[1, 4]])).item() + y.mean()
print(f"true {truth[1, 1]:.0f}, regression {regression:.0f}, factorization machine {machine:.0f}")
```

```text
true 36, regression 30, factorization machine 35
```

The regression has no data for the pair's own coefficient and falls back on the main effects. The factorization machine builds the coefficient from two vectors that other pairs taught it.

## 6. Time and leakage (article Section 3)

```bash
python examples/part2_collaborative_filtering.py
```

Sections 5 and 6 of the script measure two mistakes on the simulated log. (1) A title average that is computed over the full log predicts finished plays with an AUC of 0.743, and the honest version, as of request time, reaches 0.681. (2) The same item-to-item model scores an NDCG@10 of 0.338 on a random split and 0.212 on the last week. `data.splits.point_in_time_mean` and `data.splits.temporal_split` are the tools that avoid both.

## 7. Things to try

(1) Call `user_based_scores` with `min_support=2`. Peter joins the neighbors. What happens to Lady in the Water?

(2) Replace `range(200)` with `range(5)`. How often would you have reported the worse solution?
