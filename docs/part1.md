# Part 1: the business problem and the funnel

Article: [Part 1 on Towards AI](https://pub.towardsai.net/recommendation-systems-past-and-future-after-foundation-models-part-1-b036aee7675f). Code: [`funnel.py`](../src/evorec/funnel.py) and `cf.ContinueWatching` in [`cf.py`](../src/evorec/cf.py). Example: [`part1_funnel.py`](../examples/part1_funnel.py), about 40 seconds.

Part 1 asks how Heron gets from 1,000,000 titles to the 20 that Toby sees, in a fraction of a second. This guide repeats the arithmetic, and then finds the stage where a good title is lost.

## 1. Why a funnel exists (article Section 4, Figure 3)

Suppose that an accurate ranking model needs 0.1 millisecond to score one title. `toy.FUNNEL` holds the volumes of Figure 3.

```python
from evorec import toy
from evorec.funnel import scoring_seconds

for stage, n in toy.FUNNEL.items():
    print(f"{stage:16s}{n:>10,} titles {scoring_seconds(n, 0.1):>9.3f} s")
```

```text
catalog          1,000,000 titles   100.000 s
eligibility        900,000 titles    90.000 s
retrieval            5,000 titles     0.500 s
ranking                500 titles     0.050 s
final selection         20 titles     0.002 s
```

The full catalog takes 100 seconds, and the 500 titles that reach the ranker take 50 milliseconds. Removing the 100,000 titles that Toby may not see only saves 10 seconds, so eligibility alone does not solve the problem.

## 2. Where was the good title lost? (article Section 4)

The stages are linked in one direction. A title that retrieval drops cannot come back, however good the ranker is. `loss_report` counts, for each session, the first stage that dropped the title that the member ended up choosing.

```python
import numpy as np
from evorec.funnel import Trace, loss_report

trace = Trace(
    eligible=np.arange(10),
    retrieved=np.array([1, 2, 5, 7]),
    ranked=np.array([5, 2]),
    final=np.array([5]),
)
# Four sessions with the same funnel. The members chose titles 5, 2, 7, and 9.
report = loss_report([trace] * 4, [5, 2, 7, 9])
for stage, share in report.items():
    print(f"{stage:16s}{share:.0%}")
```

```text
eligibility     0%
retrieval       25%
ranking         25%
final selection 25%
kept            25%
```

Title 9 was never retrieved, title 7 was retrieved and ranked too low, and title 2 fell out in the final selection. This is the exercise that I suggest at the end of Part 5, and on real data it costs one afternoon for 100 sessions.

## 3. The same report on the simulated Heron log

```bash
python examples/part1_funnel.py
```

The script builds a four-stage funnel on a small Heron with 1,000 titles and takes one session per member. These rows are from [`results/part1_funnel.md`](../results/part1_funnel.md), with a diversity weight of 0.3.

| titles retrieved | lost in retrieval | lost in ranking | lost in final selection | kept |
|---|---|---|---|---|
| 33 | 53.8% | 0.0% | 9.3% | 36.7% |
| 115 | 26.4% | 11.5% | 24.8% | 37.1% |
| 261 | 11.6% | 26.5% | 25.0% | 36.7% |

Retrieving 261 titles instead of 33 cuts the retrieval loss from 53.8% to 11.6%, and the share of titles that reach the screen does not move. The ranker in this example reuses the retrieval scores, so it cannot make use of the extra titles. A ranker with its own features could, which is the subject of Part 3, Section 5.

## 4. The honest baseline (article Section 2)

Part 1 says that "Continue watching" needs no machine learning. `cf.ContinueWatching` puts the next episode of the member's last title first, and leaves the rest to another recommender. Please keep this rule in mind, because it beats the event model of Part 4 on the simulated log (an MRR of 0.180 against 0.171, see [`findings.md`](findings.md)).

## 5. Things to try

(1) Change `quota` in the last loop of `part1_funnel.py` to 400. How much of the loss moves from retrieval to ranking?

(2) Set `diversity` to 0.6. The final selection drops more of the chosen titles, which is the price of a screen without 20 near-identical mysteries.
