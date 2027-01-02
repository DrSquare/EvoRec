# From the articles to the code

Every row links a section of the series to its implementation, an example, and a test. `src/evorec/`, `examples/`, and `tests/` are omitted in the paths. A dash means that there is none. If you would like an explanation instead of a table, please start with the guides: [Part 1](part1.md), [Part 2](part2.md), [Part 3](part3.md), [Part 4](part4.md), [Part 5](part5.md), and [Part 6](part6.md).

## Words in the articles and names in the code

| The articles say | The code says |
|---|---|
| member, title | `user`, `item` |
| a play and its outcome (minutes, finished) | one row of `data.interactions.Interactions`; `value` holds the minutes and `end` the hour when the outcome became known |
| request, slate | `serving.Queries` for the models of Parts 2 to 5; `request_id` in the Heron log for the ranker |
| request group | `ranking.RankingRows.group`, the group sizes that `LGBMRanker` expects |
| temperature T | `temperature` |
| log_q, the share of all plays | `log_q="count"` in `two_tower.TwoTowerRecommender`; the alternative `"stream"` estimates the probability that a title is in the batch |
| a list computed earlier and shown later | the cache age in `serving.evaluate_at_cache_age` |
| fresh list, batch list | `serving.evaluate_at_cache_age` at age 0, and `benchmark.evaluate` |
| semantic ID (SID) | a tuple of codes, one per level |
| "Continue watching" | `cf.ContinueWatching`, printed as "item-to-item + next episode (rule)" |

## Part 1: the business problem and the funnel

| Section | Code | Example | Test |
|---|---|---|---|
| 2. "Continue watching" as an honest baseline | `cf.ContinueWatching` | `benchmark.py` | `test_evaluation.py` |
| 4. 1,000,000 titles, 100 s versus 50 ms | `funnel.scoring_seconds` | `part1_funnel.py` | `test_article_numbers.py` |
| 4 and Figure 3. 1,000,000, 900,000 eligible, 5,000, 500, 20 | `toy.FUNNEL` | `part1_funnel.py` | `test_article_numbers.py` |
| 4. Eligibility, retrieval, ranking, final selection | `funnel.Funnel` | `part1_funnel.py` | `test_algorithms.py` (selection only) |
| 4. Diversity rule against near-duplicates | `funnel.select_diverse` | `part1_funnel.py` | `test_algorithms.py` |
| 4. Where a title was lost; the exercise that closes Part 5 | `funnel.loss_report` | `part1_funnel.py` | `test_algorithms.py` |

## Part 2: data, collaborative filtering, matrix factorization

| Section | Code | Example | Test |
|---|---|---|---|
| 1. Four tables, with impressions logged | `data.heron.simulate` | all | `test_no_leakage.py` |
| 2. The 26 ratings | `toy.RATINGS` | `part2_collaborative_filtering.py` | `test_article_numbers.py` |
| 2. Blanks are unknown, not zero | `mf.fit_rating_mf` | `part2_matrix_factorization.py` | - |
| 2. Pairwise learning (BPR) | `mf.BPRMF` | `benchmark.py` | `test_algorithms.py` |
| 3. Features as of request time, temporal split | `data.splits` | `part2_collaborative_filtering.py` | `test_no_leakage.py` |
| 3. An outcome counts from when it ended (8:00 to 9:47 pm) | `data.splits.point_in_time_mean(known_at=...)` | - | `test_no_leakage.py` |
| 4. User-based filtering: 3.71, 3.00, 2.50 | `cf.user_based_scores` | `part2_collaborative_filtering.py` | `test_article_numbers.py` |
| 5. Item-based filtering, sum versus average | `cf.ItemKNN` | `part2_collaborative_filtering.py` | `test_algorithms.py` |
| 5. The item-to-item code block, as printed | `cf.ItemKNN` | - | `test_article_snippets.py` |
| 6. Matrix factorization, 131 of 200 starts | `mf.restarts` | `part2_matrix_factorization.py` | `test_article_numbers.py` |
| 6. Confidence-weighted loss | `mf.ImplicitALS` | `benchmark.py` | `test_algorithms.py` |
| 6. Factorization machine, and a pair that nobody tried | `fm`, `fm.fit_pair_dummies`, `toy.fm_pair_example` | `part2_matrix_factorization.py` | `test_algorithms.py`, `test_article_numbers.py` |

## Part 3: hybrid models, two towers, ranking, cold start

| Section | Code | Example | Test |
|---|---|---|---|
| 1. One architecture, three families | `two_tower.TwoTower(features=...)` | `part3_two_tower.py` | `test_algorithms.py` |
| 2. A 512 MB title index, approximate search | `ann` | `part3_two_tower.py` | `test_algorithms.py` |
| 3. Softmax as a logit model, McFadden's sampling | `choice` | `part3_choice_model.py` | `test_algorithms.py` |
| 3. Independence of irrelevant alternatives, a near-copy of The Night Listener | `choice.logit_probabilities` | `part3_choice_model.py` | `test_algorithms.py`, `test_article_numbers.py` |
| 3. A bonus for recommended titles (Zielnicki et al.) | `choice.fit_title_appeal` | `part3_choice_model.py` | `test_algorithms.py` |
| 4. In-batch negatives and the logQ correction; the code block, as printed | `two_tower.in_batch_loss` | `part3_two_tower.py` | `test_article_snippets.py`, `test_training.py` |
| 4. A hit 41 times in a batch, a documentary once in 244 batches | `toy.PLAY_SHARE`, `toy.BATCH` | `part3_two_tower.py` | `test_article_numbers.py` |
| 4 and Figure 4. Three titles for Toby at two temperatures | `toy.TOBY_SCORES` | `part3_two_tower.py` | `test_article_numbers.py` |
| 4. Repeated titles: all columns or one per title, depending on q | `two_tower.in_batch_loss(copies=...)` | `part3_two_tower.py`, `part3_choice_model.py` | `test_algorithms.py` |
| 4. Sampling probability from a stream | `two_tower.StreamingFrequency` | `part3_two_tower.py` | `test_algorithms.py` |
| 5. LambdaRank with request groups; the code block, as printed | `ranking.fit_ranker` | `part3_ranking.py` | `test_article_snippets.py`, `test_training.py`, `test_no_leakage.py` |
| 5. Position as a training feature, set to one value at serving | `ranking.predict` | `part3_ranking.py` | `test_training.py` |
| 6. New titles, new members, exploration | `cold_start` | `part3_cold_start.py` | `test_training.py` |
| 6. One shared bucket for the IDs of new titles | `two_tower.TwoTower` | `part3_two_tower.py` | `test_training.py` |
| 6. Uniform negatives next to in-batch negatives | `two_tower.TwoTowerRecommender(uniform=...)` | `part3_two_tower.py` | `test_training.py` |
| 7. Calibration | in the example | `part3_ranking.py` | - |
| 7. An old title index, logQ at serving time | `Served` in the example | `part3_two_tower.py` | - |

## Part 4: foundation models on event sequences

| Section | Code | Example | Test |
|---|---|---|---|
| 1. Embeddings or scores as features in another model | `ranking.fit_ranker(extra=...)` | `part5_adoption_path.py` | - |
| 2. P(next event given earlier events and context) | `sequence.EventModel` | `part4_events.py` | `test_models.py`, `test_training.py` |
| 3. Seven raw events become three tokens | `tokenization.tokenize` | `part4_events.py` | `test_article_numbers.py` |
| 3. Request-time versus post-action features | `tokenization.training_steps`, `EventModel._inputs` | `part4_events.py` | `test_no_leakage.py`, `test_training.py` |
| 4. Event weights, auxiliary genre target | `EventModelConfig` | `part4_events.py` | `test_training.py` |
| 4 and 6. Multi-token targets, half-life, cached lists | `sequence.multi_token_weights`, `serving` | `part4_cache_age.py` | `test_algorithms.py`, `test_evaluation.py` |
| 5. ID and metadata mixed by age | `EventTransformer.id_share` | `part4_events.py` | `test_models.py` |
| 5. Incremental training with new titles | `EventModel.fit(warm_start=...)` | - | `test_models.py` |
| 5. Semantic IDs, codes that match no title | `semantic_id` | `part4_semantic_ids.py` | `test_models.py`, `test_algorithms.py` |
| 6. Sampled softmax and a projection | `sequence.sampled_softmax_loss` | `part4_scaling.py` | `test_algorithms.py` |
| 6. Power law with a ceiling | `scaling` | `part4_scaling.py` | `test_algorithms.py` |
| 7. Generate, then select with a reward model | `semantic_id.rerank_with_reward` | `part4_semantic_ids.py` | - |
| 8. A stable embedding space across retrainings | `serving.procrustes_align` | `part4_events.py` | `test_algorithms.py` |
| 8. Light and heavy members | in the example | `part4_events.py` | - |

## Part 5: LLM-based ranking, evaluation, causal impact

| Section | Code | Example | Test |
|---|---|---|---|
| 1. Verbalize, read once, score the catalog | `llm_ranker.LLMRanker` | `part5_llm_ranker.py` | `test_models.py`, `test_training.py` |
| 1. The same prompts with a pretrained backbone | `llm_ranker.HFBackbone` | `part5_pretrained_llm.py` | `test_models.py` |
| 4. Precision, recall, NDCG, MRR | `metrics` | `part5_metrics.py` | `test_article_numbers.py` |
| 4. Diversity, novelty, coverage | `metrics` | `part5_metrics.py` | `test_evaluation.py` (diversity) |
| 4. Sampled metrics can reverse the order | `metrics.sampled_rank_of` | `part5_metrics.py` | `test_algorithms.py` |
| 5. Causal share of clicks from traffic shocks | `causal.causal_share_from_shocks` | `part5_causal.py` | `test_algorithms.py` |
| 5. Selection, exposure, targeting | `causal.decompose_gap` | `part5_causal.py` | `test_algorithms.py` |
| 5. 154,000 members per group | `causal.sample_size_two_proportions` | `part5_causal.py` | `test_article_numbers.py` |
| 6. Baselines first, on a temporal holdout | `benchmark` | `benchmark.py` | `test_evaluation.py` |
| 6. One integration, then p95 latency and cost | `ranking.fit_ranker(extra=...)` | `part5_adoption_path.py` | - |
| 8. A holdout group without personalization | `HeronConfig(holdout_share=...)` | `part5_causal.py` | - |
| 8. Same catalog and K, four cohort cells | `serving.hide_unavailable`, `benchmark.evaluate`, `benchmark.cohort_table` | `benchmark.py` | `test_evaluation.py` |

## Part 6: a Shopify case study, one model for search and recommendation

| Section | Code | Example | Test |
|---|---|---|---|
| 1. Near-duplicate listings, eligibility by market | `data.market.simulate_market` | `part6_generative_discovery.py` | `test_sid_llm.py` |
| 2. Three tasks as prompts that end in a semantic ID | `sid_llm.Vocab` | `part6_generative_discovery.py` | - |
| 3. OneDCG@10 with a judge grade and a static score | `sid_llm.one_dcg`, `data.market.judge_grade` | `part6_generative_discovery.py` | `test_sid_llm.py` |
| 3. RQ-KMeans without a disambiguating digit | `sid_llm.rq_kmeans`, `sid_llm.add_counter` | `part6_generative_discovery.py` | `test_sid_llm.py` |
| 3. Unique IDs, merged and split products, shared-prefix bits | `sid_llm.uniqueness`, `sid_llm.id_purity`, `sid_llm.resnik_bits` | `part6_generative_discovery.py` | `test_sid_llm.py` |
| 3 and Figure 3. One product per ID versus joint probability | `sid_llm.resolve_top_quality`, `sid_llm.resolve_joint`, `toy.BOOT_IDS` | `part6_generative_discovery.py` | `test_article_numbers.py` |
| 4. Token shares versus loss-token shares | `sid_llm.token_shares` | `part6_generative_discovery.py` | `test_sid_llm.py` |
| 4. History compression: 30 days, 90 days, purchases kept | `sid_llm.compress_history`, `toy.TOBY_SHOPPING` | `part6_generative_discovery.py` | `test_article_numbers.py` |
| 4. Discovery streams: new product, merchant, category | `sid_llm.discovery_flags` | `part6_generative_discovery.py` | `test_sid_llm.py` |
| 6. A catalog index that differs by market | `sid_llm.SIDIndex` | `part6_generative_discovery.py` | `test_sid_llm.py` |
| 6. Autoregressive versus multi-token decoding, re-scoring | `sid_llm.SIDGenerator.decode_ar`, `sid_llm.SIDGenerator.decode_mtp`, `sid_llm.SIDGenerator.rescore` | `part6_generative_discovery.py` | `test_sid_llm.py` |
| 7. Incremental pool recall | `sid_llm.incremental_pool_recall` | `part6_generative_discovery.py` | `test_sid_llm.py` |

## One rule that differs from the article on purpose

Part 4, Section 3 merges Toby's Tuesday and Wednesday sittings of Mystery A into one token, and `tokenize` does the same. The models use tokens that close at the end of each request (`merge_log(..., within_request=True)`). A token that spans two visits has not ended when the second visit begins, so the first visit would vanish from the inputs exactly when the member is about to resume the title. `test_model_inputs_do_not_reveal_a_resume` checks this.

[`findings.md`](findings.md#6-four-places-where-the-articles-and-the-code-do-not-fully-agree) lists three more places where the results of the code differ from what an article suggests.

## What is not covered

* Part 2, Section 2: cutoffs that turn clicks into positive and negative feedback (a quick return, a long visit). The Heron log has minutes and not clicks.
* Part 4, Section 3: sparse attention for histories of thousands of events.
* Part 4, Section 7: the reinforcement learning step of OneRec.
* Part 5, Section 3: conversational recommendation.
* Part 5, Section 7: GenPage, one model for the whole page.
* Part 6, Section 2: personalized search with an LLM-written buyer profile.
* Part 6, Section 5: the LLM judge, GRPO, and distillation from task experts.
* Part 6, Section 6: the GPU-resident catalog index (STATIC) and the latency at 100 requests per second.

## Where the code is simpler than the systems in the articles

| System | What is different here |
|---|---|
| Netflix foundation model | 0.2M parameters instead of about 1B, and a full softmax over 1,000 titles. The age-dependent mix is a gate with two parameters instead of an attention layer, and it starts with the shape that it is supposed to have. |
| TIGER | Residual k-means instead of a residual-quantized autoencoder, and a decoder-only transformer instead of an encoder-decoder. New titles get an equal share of their prefix, where TIGER admits them with a separate rule. |
| GenRec | The default backbone has about 0.1M parameters and is trained from scratch on Heron text, so it has no outside knowledge. `HFBackbone` reads the prompts with a pretrained model and trains only a ranking head. It was tested with a small, randomly initialized network, and no pretrained weights were run. |
| SID-LLM (Shopify) | A two-layer transformer of about 0.1M parameters trained from scratch, instead of LFM2-2.6B. One backbone carries both the autoregressive and the multi-token heads, where Shopify trains two models. The re-scoring step uses the autoregressive head, where Shopify trains a separate 350M-parameter ranker. The judge is a rule on type and attributes. |
| Sharma et al. (2015) | The shock-based estimator follows the idea of the paper on simulated logs with a known answer. It is not a replication on Amazon data. |
