# EvoRec

Companion code for my six-part Medium series, **Recommendation Systems: Past and Future after Foundation Models**.

It is not easy to find code that covers the whole path from a 2003-style similarity score to a 2026-style LLM ranker on the same data. This repository is my attempt. The main methods of the series have small implementations that run on a laptop CPU. The numbers that the articles compute by hand are checked by tests, and nine recommenders are compared on one holdout.

As in the articles, the running example is Heron, a hypothetical video service, and Toby, a member who opens it on Saturday at 8:00 pm. Part 6, the Shopify case study, needs a store instead, so it uses a small simulated marketplace. Please note that Heron, the marketplace, and their logs are simulated. I also report results on MovieLens-100K, because a simulation can only show what its author has put into it.

## 1. Start here

Pick the part that you are reading. Each guide follows the sections of its article, with short code blocks that you can paste into Python and the output that you should see.

| Part | What the code shows | Article | Guide |
|---|---|---|---|
| 1 | Why 1,000,000 titles need a funnel, and the stage where a good title is lost | [Read](https://pub.towardsai.net/recommendation-systems-past-and-future-after-foundation-models-part-1-b036aee7675f) | [part1.md](docs/part1.md) |
| 2 | 26 ratings, two neighbors, and three failures that also happen with 100 million ratings | [Read](https://pub.towardsai.net/recommendation-systems-past-and-future-after-foundation-models-part-2-022798168d97) | [part2.md](docs/part2.md) |
| 3 | Two towers as a logit model, the logQ correction, ranking, cold start | forthcoming | [part3.md](docs/part3.md) |
| 4 | Seven events become three tokens, semantic IDs, cached lists, scaling | forthcoming | [part4.md](docs/part4.md) |
| 5 | NDCG by hand, sample size, incremental plays, an LLM-style ranker | forthcoming | [part5.md](docs/part5.md) |
| 6 | One model for search and recommendation, a Shopify case study | forthcoming | [part6.md](docs/part6.md) |

If you only have one hour, I suggest Parts 2 and 3, because everything after them reuses their ideas: a similarity score, a vector for each title, and a loss over sampled titles.

## 2. Quick start

You need Python 3.10 or later. The Heron examples need no GPU, no API key, and no download.

```bash
git clone https://github.com/DrSquare/EvoRec.git
cd EvoRec
python -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

The `pip install torch` line is optional. It selects the CPU build, which is a much smaller download on Linux. Now run the first example, which takes about 20 seconds:

```bash
python examples/part2_collaborative_filtering.py
```

Its third section answers the question of Part 2, i.e., what Toby should watch tonight. You can get the same answer in Python:

```python
import numpy as np
from evorec import toy
from evorec.cf import user_based_scores

scores, neighbors = user_based_scores(toy.RATINGS, toy.TOBY)
print("similar members:", ", ".join(toy.MEMBERS[v] for v in neighbors))
for i in np.argsort(-scores):
    if np.isfinite(scores[i]):
        print(f"{toy.FILMS[i]:20s}{scores[i]:.2f}")
```

```text
similar members: Michael, July
The Night Listener  3.71
Just My Luck        3.00
Lady in the Water   2.50
```

Did you get 3.71, 3.00, and 2.50? These are the numbers in Section 4 of the article, and your installation works.

## 3. How to go from an article to the code

(1) Read the guide of the part. It names the functions that matter and shows them on a few rows.

(2) Run the script of the part. The scripts live in [`examples/`](examples), print their results section by section, and save the main tables in [`results/`](results). The run times below are rough values for two CPU cores. Expect up to twice as long if the machine is busy.

| Part | Scripts |
|---|---|
| 1 | [`part1_funnel.py`](examples/part1_funnel.py) (40 s) |
| 2 | [`part2_collaborative_filtering.py`](examples/part2_collaborative_filtering.py) (20 s), [`part2_matrix_factorization.py`](examples/part2_matrix_factorization.py) (20 s) |
| 3 | [`part3_two_tower.py`](examples/part3_two_tower.py) (2 min), [`part3_choice_model.py`](examples/part3_choice_model.py) (2 min), [`part3_ranking.py`](examples/part3_ranking.py) (1 min), [`part3_cold_start.py`](examples/part3_cold_start.py) (40 s) |
| 4 | [`part4_events.py`](examples/part4_events.py) (13 min), [`part4_cache_age.py`](examples/part4_cache_age.py) (4 min), [`part4_semantic_ids.py`](examples/part4_semantic_ids.py) (4 min), [`part4_scaling.py`](examples/part4_scaling.py) (6 min) |
| 5 | [`part5_metrics.py`](examples/part5_metrics.py) (1 min), [`part5_causal.py`](examples/part5_causal.py) (20 s), [`part5_adoption_path.py`](examples/part5_adoption_path.py) (3 min), [`part5_llm_ranker.py`](examples/part5_llm_ranker.py) (14 min), [`part5_pretrained_llm.py`](examples/part5_pretrained_llm.py) (needs a pretrained model) |
| 6 | [`part6_generative_discovery.py`](examples/part6_generative_discovery.py) (40 min) |
| all | [`benchmark.py`](examples/benchmark.py) (8 min), nine recommenders on the same holdout |

(3) Look up a single section in [`docs/article_map.md`](docs/article_map.md). It links the sections of the six articles to a function, a script, and a test, e.g., Part 3, Section 4 to `two_tower.in_batch_loss`. It also lists what the code does not cover.

(4) Change something. Each guide ends with two small experiments. For the scripts that take minutes, set the environment variable `EVOREC_SMALL=1` to run them on a tiny log, where most of them finish in less than a minute. The numbers then mean nothing, but every step runs.

The library itself has one file per method in [`src/evorec/`](src/evorec), and the order of the modules follows the articles.

```text
src/evorec/
  toy.py     the small examples of the articles, as data
  data/      the Heron log, MovieLens, the marketplace, and time-based splits
  Part 1     funnel.py
  Part 2     cf.py, mf.py, fm.py
  Part 3     choice.py, two_tower.py, ann.py, ranking.py, cold_start.py
  Part 4     tokenization.py, sequence.py, semantic_id.py, scaling.py, serving.py
  Part 5     llm_ranker.py, metrics.py, causal.py, benchmark.py
  Part 6     sid_llm.py
```

## 4. What came out of it

I ran all methods on one holdout, and several results surprised me. Figure 1 below shows the comparison with batch lists.

![Figure 1. NDCG@10 of nine recommenders on two data sets](results/figures/benchmark.png)

Figure 1. Batch lists on the same holdout. Settings were chosen on a validation period, with a grid of four settings per model. Ties within 0.001 went to the simpler setting.

(1) A newer model does not always win. On MovieLens-100K, the event model of Part 4 (an NDCG@10 of 0.160) beats item-to-item filtering (0.137). On Heron, item-to-item filtering, a method from 2003, ties with it (0.214 versus 0.216), and item-to-item filtering plus a "next episode first" rule beats both (0.235).

(2) The event model was more useful as a feature than as a replacement. Added to an existing ranker, it raised the NDCG@10 on random slates from 0.477 to 0.490 (gain 0.013, 95% interval 0.006 to 0.022). Alone, it scored 0.449.

(3) The logQ correction decides what a two-tower model learns. Without it, NDCG@10 falls from 0.188 to 0.060. The treatment of repeated titles must match the definition of q: with a mismatch, the same estimator falls from 0.195 to 0.151.

(4) The plays that a dashboard credits to a page say little about personalization. Heron's personalized home page is credited with 24.1 plays per member, and a page of popular titles with 22.2. The holdout group shows that personalization added 2.8 plays per member (95% interval 0.9 to 4.8).

(5) Some published gains did not appear at this scale, e.g., multi-token training for cached lists (Netflix) and the joint-probability rule (Shopify). I report these results as they are.

[`docs/findings.md`](docs/findings.md) has the full story with two more figures, the likely reasons, and four places where the articles and the code do not fully agree.

## 5. What this repository is not

(1) It is not a library for production. The catalogs have 1,000 to 1,700 titles, the event model has 0.2M parameters, and the nearest-neighbor index is about 30 lines of NumPy.

(2) It is not evidence about LLMs. The default backbone of the LLM-style ranker is a small transformer that has read only Heron logs. `part5_pretrained_llm.py` accepts a pretrained model from Hugging Face, but it was tested only with a small random network.

(3) It is not a replication of the Netflix, Google, Kuaishou, Amazon, or Shopify results that the articles cite. Those ran on private data. The end of [`docs/article_map.md`](docs/article_map.md#where-the-code-is-simpler-than-the-systems-in-the-articles) lists where the code is simpler than the original systems.

## 6. MovieLens-100K

The license of MovieLens does not allow redistribution, so please download it from [GroupLens](https://grouplens.org/datasets/movielens/100k/) and pass the folder:

```bash
python examples/benchmark.py --dataset ml-100k --path /path/to/ml-100k --repeats 3
```

Most members rated all their films within a short time, so a single cutoff date leaves fewer than 100 returning members. I hold out the last 20% of each member's ratings instead. This respects the order within a member, but a model can see what other members did later. The timestamps also record when a rating was typed and not when the film was watched.

## 7. Tests

```bash
pytest -m "not slow"     # 3 to 5 minutes, no long training
pytest                   # about 15 minutes, also runs every example on a tiny log
```

Three test files connect the code to the articles. (1) [`test_article_numbers.py`](tests/test_article_numbers.py) recomputes every number that the articles compute, such as the 3.71 above. (2) [`test_article_snippets.py`](tests/test_article_snippets.py) runs the code blocks of the articles as printed and compares them with the library. (3) [`test_docs.py`](tests/test_docs.py) runs the code blocks of this page and of the guides, and checks the output and the links. If you find a number in an article that the code does not reproduce, please open an issue.

The tables in `results/` come from the scripts in Section 3. Two of them use three simulated logs: `part4_cache_age.py --worlds 3` and `part5_adoption_path.py --worlds 3`. Two more scripts belong to the benchmark: [`tune.py`](examples/tune.py) repeats the search over settings on the validation period, and [`make_figures.py`](examples/make_figures.py) redraws the figures from the saved tables. Another version of PyTorch moved the NDCG@10 in these tables by up to 0.004, and recall on new titles, which rests on 371 plays, by up to 0.014. The conclusions did not change.

## 8. References

The articles contain the full list. The implementations follow these papers most closely.

1. Frejinger, E., Bierlaire, M., Ben-Akiva, M. Sampling of Alternatives for Route Choice Modeling. Transportation Research Part B 43(10), 2009.
2. Hsiao, K.-J., Feng, Y., Lamkhede, S. Foundation Model for Personalized Recommendation. Netflix Technology Blog, 2025.
3. Hu, Y., Koren, Y., Volinsky, C. Collaborative Filtering for Implicit Feedback Datasets. ICDM, 2008.
4. Kang, W.-C., McAuley, J. Self-Attentive Sequential Recommendation. ICDM, 2018.
5. Kangaspunta, J., Hajji, K., Fofadiya, D., et al. Generative Search and Recommendation at Shopify. arXiv:2611.08804, 2026.
6. Koren, Y., Bell, R., Volinsky, C. Matrix Factorization Techniques for Recommender Systems. IEEE Computer 42(8), 2009.
7. Krichene, W., Rendle, S. On Sampled Metrics for Item Recommendation. KDD, 2020.
8. Li, Y., Sehgal, S., Rao, A., et al. GenRec: An LLM-Backed Recommendation Ranker at Netflix. arXiv:2608.10257, 2026.
9. Linden, G., Smith, B., York, J. Amazon.com Recommendations: Item-to-Item Collaborative Filtering. IEEE Internet Computing 7(1), 2003.
10. McFadden, D. Modeling the Choice of Residential Location. Transportation Research Record 673, 1978.
11. Rajput, S., Mehta, N., Singh, A., et al. Recommender Systems with Generative Retrieval. NeurIPS, 2023.
12. Rendle, S. Factorization Machines. ICDM, 2010.
13. Rendle, S., Freudenthaler, C., Gantner, Z., Schmidt-Thieme, L. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI, 2009.
14. Segaran, T. Programming Collective Intelligence. O'Reilly Media, 2007. The 26 ratings are adapted from Chapter 2.
15. Sharma, A., Hofman, J. M., Watts, D. J. Estimating the Causal Impact of Recommendation Systems from Observational Data. EC, 2015.
16. Xu, Q., Hsiao, K.-J., Bhattacharya, M. Towards Generalizable and Efficient Large-Scale Generative Recommenders. Netflix Technology Blog, 2026.
17. Yang, J., Yi, X., Cheng, D. Z., et al. Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations. WWW Companion, 2020.
18. Yi, X., Yang, J., Hong, L., et al. Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations. RecSys, 2019.
19. Zielnicki, K., Aridor, G., Bibaut, A., et al. The Value of Personalized Recommendations: Evidence from Netflix. arXiv:2511.07280, 2025.

## 9. License

The code is released under the [MIT License](LICENSE). MovieLens-100K is not part of this repository and has its own terms (Section 6).
