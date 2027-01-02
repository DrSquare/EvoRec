# Part 3: two towers, choice models, ranking, and cold start

Article: Part 3 (forthcoming). Code: [`two_tower.py`](../src/evorec/two_tower.py), [`choice.py`](../src/evorec/choice.py), [`ann.py`](../src/evorec/ann.py), [`ranking.py`](../src/evorec/ranking.py), and [`cold_start.py`](../src/evorec/cold_start.py). Examples: [`part3_two_tower.py`](../examples/part3_two_tower.py) and [`part3_choice_model.py`](../examples/part3_choice_model.py) (about 2 minutes each), [`part3_ranking.py`](../examples/part3_ranking.py) (1 minute), and [`part3_cold_start.py`](../examples/part3_cold_start.py) (40 seconds).

Part 3 trains a retrieval model with a loss that economists have used since the 1970s. The guide starts with the three titles of Figure 4, and then follows the two details that decide whether the training works: the temperature and the logQ correction.

## 1. Temperature (article Section 4, Figure 4)

The softmax over titles is a logit model, and `logit_probabilities` computes it. The dot products for Toby are in `toy.TOBY_SCORES`.

```python
from evorec import toy
from evorec.choice import logit_probabilities

scores = list(toy.TOBY_SCORES.values())
for title, sharp, soft in zip(
    toy.TOBY_SCORES, logit_probabilities(scores, 0.1), logit_probabilities(scores, 0.5)
):
    print(f"{title:20s} T = 0.1: {sharp:5.1%}   T = 0.5: {soft:5.1%}")
```

```text
The Night Listener   T = 0.1: 95.2%   T = 0.5: 55.7%
Harbor Lights        T = 0.1:  4.7%   T = 0.5: 30.6%
Just My Luck         T = 0.1:  0.1%   T = 0.5: 13.7%
```

## 2. The logQ correction, by hand (article Section 4)

A hit with 1% of the plays and a documentary with 1 play in 1,000,000 enter a batch of 4,096 at very different rates. The correction weights each appearance by 1/q.

```python
import numpy as np

hit, niche = toy.PLAY_SHARE["hit"], toy.PLAY_SHARE["niche documentary"]
print(f"the hit appears {toy.BATCH * hit:.0f} times in a batch and is weighted by {1 / hit:,.0f}")
print(f"the documentary appears once in {1 / (toy.BATCH * niche):.0f} batches, {1 / niche:,.0f}")
print(f"if log q is left on at serving: +{np.log(hit / niche):.1f} for the documentary")
```

```text
the hit appears 41 times in a batch and is weighted by 100
the documentary appears once in 244 batches, 1,000,000
if log q is left on at serving: +9.2 for the documentary
```

The last line is mistake (4) in Section 7 of the article. The correction belongs to training only, because at serving time it would lift the documentary by 9.2 logit points over the hit.

## 3. The training step (article Section 4, code block)

`in_batch_loss` contains the lines of the article's code block. [`test_article_snippets.py`](../tests/test_article_snippets.py) runs the block as printed and checks that both give the same number.

```python
import torch
import torch.nn.functional as F
from evorec.two_tower import in_batch_loss

torch.manual_seed(0)
user = F.normalize(torch.randn(6, 8), dim=-1)
item = F.normalize(torch.randn(6, 8), dim=-1)
title = torch.tensor([7, 7, 2, 7, 5, 9])  # title 7 was played three times in this batch
share = torch.tensor([0.5, 0.5, 0.1, 0.5, 0.2, 0.2])  # of all plays

logits = user @ item.T / 0.1 - share.log()
by_hand = F.cross_entropy(logits, torch.arange(6))
library = in_batch_loss(user, item, title, share.log(), temperature=0.1, copies="keep")
print(f"{by_hand:.4f} {library:.4f}")
```

```text
3.5885 3.5885
```

What about title 7, which fills three columns? The article gives the rule, and `copies` implements it.

| If q is | then | setting | NDCG@10 |
|---|---|---|---|
| the title's share of all plays | keep every column | `log_q="count"`, `copies="keep"` | 0.188 |
| the probability that the title is in the batch | keep one column per title | `log_q="stream"`, `copies="once"` | 0.195 |
| the probability that the title is in the batch | (mistake) keep every column | `log_q="stream"`, `copies="keep"` | 0.151 |

Please note that the first two rows are a tie. Two seeds of the same model differ by 0.013 (0.188 and 0.201), so only the third row is a real difference. An earlier version of this repository paired the stream estimate with repeated columns and reported 0.150 as a weakness of the estimator. The error was mine, in the pairing.

## 4. Two towers on Heron (article Sections 1, 2, 4, 6, and 7)

```bash
python examples/part3_two_tower.py
```

The script trains one architecture with IDs, with metadata, and with both, and then makes the mistakes of Section 7 on purpose. These rows are from [`results/part3_two_tower.md`](../results/part3_two_tower.md).

| model | NDCG@10 | Recall@10, new titles |
|---|---|---|
| IDs only (collaborative) | 0.192 | 0.000 |
| metadata only (content) | 0.171 | 0.102 |
| both (hybrid) | 0.188 | 0.113 |
| both, no logQ in training | 0.060 | 0.024 |
| both, logQ subtracted again at serving | 0.015 | 0.561 |
| both, title index from an older training | 0.004 | 0.000 |

Three readings are useful. (1) IDs alone are as good as the hybrid model overall, and they find none of the new titles. An average over all plays hides this. (2) Without the correction, the model learns lift (the probability of a play divided by the popularity of the title), which is a different question. (3) A member vector and a title vector from two trainings do not belong to the same space, and the score falls to chance.

## 5. Harbor Lights on its release day (article Section 6)

Harbor Lights has no plays before the cutoff. With IDs only, it ranks 235 of 1,000 for Toby, tied with every other title without a play. With metadata, it ranks 29. All untrained IDs share one bucket, and `id_dropout` sends 10% of the known IDs there during training, so that the title tower learns to work without an ID.

The article also suggests uniform negatives, and `TwoTowerRecommender(uniform=128)` adds them to each batch. On Heron they change little: NDCG@10 is 0.193, and recall on new titles is 0.075, compared with 0.113 and 0.086 for two seeds without them. There is one trap. If the draws include titles that were not released when the play happened, the model learns that every new title is a bad one. In my first version, recall on new titles fell to 0.000 for this reason. The code now hides a drawn title from plays before its release.

## 6. The choice model behind the loss (article Section 3)

```bash
python examples/part3_choice_model.py
```

The script knows the true coefficients, because it simulates the choices. It shows four results. (1) With 50 sampled alternatives out of 5,000, a logit model recovers the truth if the sampling rule is accounted for, and loses the popularity effect if it is not (0.01 instead of 0.80). (2) With q as the share of plays, keeping the copies of a title gives a coefficient of 1.500 and masking them gives 1.523, where the truth is 1.50. (3) A near-copy of The Night Listener takes the same 35.8% from every title, which is the red bus/blue bus problem. (4) Without a recommendation bonus, three promoted titles look better than they are.

The fourth result follows the utility of Zielnicki et al. (2025). `choice.fit_title_appeal` estimates one constant per title, with and without the bonus.

| average appeal | 3 promoted titles | 9 other titles | bonus |
|---|---|---|---|
| truth | −3.89 | −4.02 | 1.10 |
| without the bonus | −2.87 | −3.86 | |
| with the bonus | −3.96 | −4.05 | 1.16 |

## 7. Ranking inside a request (article Section 5)

```bash
python examples/part3_ranking.py
```

The ranker is the article's `LGBMRanker` with 300 trees and a learning rate of 0.05, and each request with its 20 titles is one group. On slates that Heron ordered at random, it reaches an NDCG@10 of 0.469, and a classifier on pooled rows reaches 0.460. The difference of 0.009 has a 95% interval of −0.004 to 0.020, so this log cannot tell the two apart.

The row to look at is "order that Heron showed." On random slates this order contains no information, and it still scores 0.528, because members play what sits at the top. Heron's log would flatter any model that copies the old order.

## 8. Cold start (article Section 6)

```bash
python examples/part3_cold_start.py
```

The report splits the requests into new and existing members by new and existing titles. Item-to-item filtering has the best recall for existing members and existing titles (0.226) and exactly zero in the other three cells. The last section of the script repeats the arithmetic of the article: if 5% of the requests get 10% worse and 95% get 1% better, the average still rises by 0.45%.

## 9. Things to try

(1) Set the temperature of `TwoTowerRecommender` to 0.05, which is the value in the YouTube test that the article quotes. What happens to recall on new titles?

(2) In `part3_choice_model.py`, promote 1 title instead of 3. Does the bias in its appeal shrink?
