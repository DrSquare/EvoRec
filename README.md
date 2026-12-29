# EvoRec

Companion code for my five-part Medium series, **Recommendation Systems: Past and Future after Foundation Models**.

It is not easy to find code that covers the whole path from a 2003-style similarity score to a 2026-style LLM ranker on the same data. This repository is my attempt. The main algorithms of the series have small implementations that run on a laptop CPU, the numbers that the articles compute by hand are pinned by tests, and the models are compared on one holdout, one catalog, and one K.

As in the articles, the running example is Heron, a hypothetical video service, and Toby, a member who opens it on Saturday at 8:00 pm. Please note that Heron and its logs are simulated. I also report results on MovieLens-100K, because a simulation can only show what its author has put into it.

## 1. Quick start

```bash
git clone https://github.com/DrSquare/EvoRec.git && cd EvoRec
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, a smaller CPU build
pip install -e ".[dev]"

python examples/part2_collaborative_filtering.py    # 10 seconds: which title should Toby watch?
pytest -m "not slow"                                # 1 to 2 minutes
```

Python 3.10 or later is needed. The Heron examples need no GPU, no API key, and no download.

## 2. What is in each part

| Part | Topic | Example | Run time* |
|---|---|---|---|
| 1 | The funnel, and the stage where a good title is lost | [`part1_funnel.py`](examples/part1_funnel.py) | 20 s |
| 2 | 26 ratings, neighbors, item-to-item, leakage | [`part2_collaborative_filtering.py`](examples/part2_collaborative_filtering.py) | 10 s |
| 2 | Matrix factorization from 200 starts, factorization machines | [`part2_matrix_factorization.py`](examples/part2_matrix_factorization.py) | 5 s |
| 3 | Two-tower retrieval, logQ, nearest-neighbor search | [`part3_two_tower.py`](examples/part3_two_tower.py) | 1 min |
| 3 | The same loss as a logit model with sampled alternatives | [`part3_choice_model.py`](examples/part3_choice_model.py) | 1 min |
| 3 | LambdaRank with request groups, position bias, calibration | [`part3_ranking.py`](examples/part3_ranking.py) | 30 s |
| 3 | New titles, new members, exploration | [`part3_cold_start.py`](examples/part3_cold_start.py) | 20 s |
| 4 | Seven events become three tokens, event model, ablations | [`part4_events.py`](examples/part4_events.py) | 13 min |
| 4 | Training objective versus cache age | [`part4_cache_age.py`](examples/part4_cache_age.py) | 4 min |
| 4 | Semantic IDs and generative retrieval | [`part4_semantic_ids.py`](examples/part4_semantic_ids.py) | 4 min |
| 4 | Model size, the ceiling, and the output layer | [`part4_scaling.py`](examples/part4_scaling.py) | 6 min |
| 5 | An LLM-style ranker in two phases | [`part5_llm_ranker.py`](examples/part5_llm_ranker.py) | 14 min |
| 5 | The same prompts with a pretrained model | [`part5_pretrained_llm.py`](examples/part5_pretrained_llm.py) | needs a download |
| 5 | NDCG by hand, and how sampled metrics mislead | [`part5_metrics.py`](examples/part5_metrics.py) | 30 s |
| 5 | Causal share of clicks, holdout group, sample size | [`part5_causal.py`](examples/part5_causal.py) | 10 s |
| 5 | The event model as one feature in an existing ranker | [`part5_adoption_path.py`](examples/part5_adoption_path.py) | 2 min |
| all | Nine recommenders on the same holdout | [`benchmark.py`](examples/benchmark.py) | 8 min |

\* On two CPU cores. [`docs/article_map.md`](docs/article_map.md) links each section of the articles to its code, example, and test. The main tables are in [`results/`](results).

## 3. Does a newer model win?

Figure 1 below compares the models when one list per member is computed at a cutoff and then used for the whole test period.

![Figure 1](results/figures/benchmark.png)
Figure 1. Batch lists on the same holdout. Settings were chosen on a validation period, with a grid of four settings per model. Ties within 0.001 went to the simpler setting.

On MovieLens-100K, the event model (0.160) and the two-tower model (0.157) are better than item-to-item filtering (0.137), and the paired intervals exclude zero. On Heron, item-to-item filtering, a method from 2003, ties with the event model (0.214 versus 0.216). The best score there (0.235) belongs to item-to-item filtering plus one rule: put the next episode of the member's last title first. This is the reason that Part 2 asks for a tuned simple baseline in every benchmark.

What if the list is computed when Toby opens the app? Then the model can read his latest events, which is what an event model is made for. Figure 2 below shows this case.

![Figure 2](results/figures/fresh_lists.png)
Figure 2. Fresh lists on three simulated Heron logs, split by the kind of play.

On all plays, the event model has an MRR of 0.171, and item-to-item filtering reaches 0.117. Where does this gain come from? All of it comes from next episodes, which are 8.3% of the plays. On all other plays, the event model scores 0.102 and item-to-item filtering 0.113. The rule from Part 1 ("Continue watching" needs no machine learning) reaches 0.180, and it is better than the event model on each of the three logs.

Please note that Heron members watch series in order because I programmed them that way. The lesson is about the evaluation. Before you credit a sequence model with understanding taste, split the test plays by what a rule could have found.

## 4. Where the event model did help

Part 5 suggests adding a foundation model to an existing ranker as one more feature. On Heron, this worked better than replacing the ranker. On random slates from three logs, the score of the event model raised the NDCG@10 of a LambdaRank model from 0.477 to 0.490 (gain 0.013, 95% interval 0.005 to 0.021), and the event model alone scored 0.449. Part of any such gain can come from fresh history alone, so I also added an item-to-item score that reads the same events. It raised the score by 0.005 (−0.001 to 0.011), and the event model added another 0.008 (0.001 to 0.016) on top of it.

The event model can also rank new titles from their metadata. Its Recall@10 for titles without a play in training was 0.157 with batch lists. The two-tower model, which reads the same metadata, reached 0.134, and item-to-item filtering is at zero by construction.

## 5. The objective and the cache age

Part 4 reports that Netflix improved cached lists by training on several future titles instead of the next one. Figure 3 below repeats the idea on Heron.

![Figure 3](results/figures/cache_age.png)
Figure 3. MRR of the next new title by the age of the cached list, on three simulated logs. The models are trained once, and scoring starts 48 hours later, so that no list is older than its model. Bands are 95% intervals that resample members.

I could not reproduce the gain. With fresh lists, a half-life of 12 hours is worse than the next-title objective by 0.013. The gap shrinks with the age of the cache, and at 48 hours it is 0.0018 (95% interval 0.0003 to 0.0034). A half-life of 48 hours is worse at every age. The direction agrees with the Netflix post, and the win does not. Please note that my target is the next new title, while Netflix evaluated three tasks of its own.

My first run did show a small win at 48 hours. It went away when I corrected the evaluation, by leaving out the plays that the player started by itself and by letting the model see plays that had started but not ended. Two more logs did not bring it back.

## 6. What else I learned while running the numbers

(1) The logQ correction decides what a two-tower model estimates. With it, the score follows the probability of a play. Without it, the score follows lift, i.e., the probability divided by popularity, and NDCG@10 falls from 0.189 to 0.060. Adding T × log q back at serving time restores it to 0.200, but Recall@10 for new titles falls from 0.113 to zero, because a title without plays has the smallest q. Choice modelers will recognize the first part: the sampling rule only moves the popularity term. Estimating q from the stream, as in Yi et al. (2019), gave 0.150 here. That method measures the chance that a title is in the batch, and in a catalog of 1,000 titles the largest hits appear about 5 times in each batch.

(2) With the logQ correction, repeated titles in a batch can stay. In a simulation with a true coefficient of 1.50, keeping them gives 1.500 and masking them gives 1.523. For NDCG@10 the choice does not matter (0.189 versus 0.188).

(3) A Semantic ID does not help a new title by itself. The model knows the shared prefix, but the last digit is new. Recall on new titles was exactly zero until I handled that digit separately, and then it was 0.027.

(4) Three model sizes say little about a ceiling. From my three smallest models, the estimated ceiling was 0.277, and the 95% interval ran from 0.174 to no upper limit. Five sizes gave 0.159 (0.153 to 0.166).

(5) Position bias alone earns an NDCG@10 of 0.53. On slates that Heron ordered at random, the logged order scores 0.53 and a new random order scores 0.24, because members play what sits at the top.

(6) The plays that a dashboard credits to a page say little about personalization. On Heron, the personalized home page is credited with 24.1 plays per member. A holdout group that only sees popular titles credits 22.2 plays to its home page. Personalization itself added 2.8 plays per member in total (95% interval 0.9 to 4.8), and I only know this because of the holdout.

(7) Several ideas from Parts 4 and 5 made no measurable difference here: watch time as an input, request-time features, event weights, the auxiliary genre target, the reward-based selection step, and Phase 1 of the LLM-style ranker. Most of these differences are no larger than the one between two training seeds of the same model. At this scale, a null result says little about a model with 1 billion parameters.

## 7. MovieLens-100K

The license of MovieLens does not allow redistribution, so please download it from [GroupLens](https://grouplens.org/datasets/movielens/100k/) and pass the folder:

```bash
python examples/benchmark.py --dataset ml-100k --path /path/to/ml-100k --repeats 3
```

Most members rated all their films within a short time, so a single cutoff date leaves fewer than 100 returning members. I hold out the last 20% of each member's ratings instead. This respects the order within a member, but a model can see what other members did later. The timestamps also record when a rating was typed and not when the film was watched.

## 8. What this repository is not

(1) It is not a library for production. The catalogs have 1,000 to 1,700 titles, the event model has 0.2M parameters, and the nearest-neighbor index is about 30 lines of NumPy.

(2) It is not evidence about LLMs. The default backbone of the LLM-style ranker is a small transformer that has read only Heron logs. `part5_pretrained_llm.py` accepts a pretrained model from Hugging Face, but it was tested only with a small random network.

(3) It is not a replication of the Netflix, Google, Kuaishou, or Amazon results that the articles cite. Those ran on private data. [`docs/article_map.md`](docs/article_map.md) lists what is not covered and where the code is simpler than the original systems.

## 9. References

The articles contain the full list. The implementations follow these papers most closely.

1. Frejinger, E., Bierlaire, M., Ben-Akiva, M. Sampling of Alternatives for Route Choice Modeling. Transportation Research Part B 43(10), 2009.
2. Hsiao, K.-J., Feng, Y., Lamkhede, S. Foundation Model for Personalized Recommendation. Netflix Technology Blog, 2025.
3. Hu, Y., Koren, Y., Volinsky, C. Collaborative Filtering for Implicit Feedback Datasets. ICDM, 2008.
4. Kang, W.-C., McAuley, J. Self-Attentive Sequential Recommendation. ICDM, 2018.
5. Koren, Y., Bell, R., Volinsky, C. Matrix Factorization Techniques for Recommender Systems. IEEE Computer 42(8), 2009.
6. Krichene, W., Rendle, S. On Sampled Metrics for Item Recommendation. KDD, 2020.
7. Li, Y., Sehgal, S., Rao, A., et al. GenRec: An LLM-Backed Recommendation Ranker at Netflix. arXiv:2608.10257, 2026.
8. Linden, G., Smith, B., York, J. Amazon.com Recommendations: Item-to-Item Collaborative Filtering. IEEE Internet Computing 7(1), 2003.
9. McFadden, D. Modeling the Choice of Residential Location. Transportation Research Record 673, 1978.
10. Rajput, S., Mehta, N., Singh, A., et al. Recommender Systems with Generative Retrieval. NeurIPS, 2023.
11. Rendle, S. Factorization Machines. ICDM, 2010.
12. Rendle, S., Freudenthaler, C., Gantner, Z., Schmidt-Thieme, L. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI, 2009.
13. Segaran, T. Programming Collective Intelligence. O'Reilly Media, 2007. The 26 ratings are adapted from Chapter 2.
14. Sharma, A., Hofman, J. M., Watts, D. J. Estimating the Causal Impact of Recommendation Systems from Observational Data. EC, 2015.
15. Xu, Q., Hsiao, K.-J., Bhattacharya, M. Towards Generalizable and Efficient Large-Scale Generative Recommenders. Netflix Technology Blog, 2026.
16. Yi, X., Yang, J., Hong, L., et al. Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations. RecSys, 2019.
17. Zielnicki, K., Aridor, G., Bibaut, A., et al. The Value of Personalized Recommendations: Evidence from Netflix. arXiv:2511.07280, 2025.

## 10. License

The code is released under the [MIT License](LICENSE). MovieLens-100K is not part of this repository and has its own terms (Section 7).
