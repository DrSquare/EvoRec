# From the articles to the code

Every row links a section of the series to its implementation, an example, and a test. `src/evorec/`, `examples/`, and `tests/` are omitted in the paths. A dash means that there is none.

## Part 1: the business problem and the funnel

| Section | Code | Example | Test |
|---|---|---|---|
| 2. "Continue watching" as an honest baseline | `cf.ContinueWatching` | `benchmark.py` | `test_evaluation.py` |
| 4. 1,000,000 titles, 100 s versus 50 ms | `funnel.scoring_seconds` | `part1_funnel.py` | `test_article_numbers.py` |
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
| 4. User-based filtering: 3.71, 3.00, 2.50 | `cf.user_based_scores` | `part2_collaborative_filtering.py` | `test_article_numbers.py` |
| 5. Item-based filtering, sum versus average | `cf.ItemKNN` | `part2_collaborative_filtering.py` | `test_algorithms.py` |
| 6. Matrix factorization, 131 of 200 starts | `mf.restarts` | `part2_matrix_factorization.py` | `test_article_numbers.py` |
| 6. Confidence-weighted loss | `mf.ImplicitALS` | `benchmark.py` | `test_algorithms.py` |
| 6. Factorization machine | `fm` | `part2_matrix_factorization.py` | `test_algorithms.py` |

## Part 3: hybrid models, two towers, ranking, cold start

| Section | Code | Example | Test |
|---|---|---|---|
| 1. One architecture, three families | `two_tower.TwoTower(features=...)` | `part3_two_tower.py` | `test_algorithms.py` |
| 2. A 512 MB title index, approximate search | `ann` | `part3_two_tower.py` | `test_algorithms.py` |
| 3. Softmax as a logit model, McFadden's sampling | `choice` | `part3_choice_model.py` | `test_algorithms.py` |
| 3. Independence of irrelevant alternatives | `choice.logit_probabilities` | `part3_choice_model.py` | `test_algorithms.py` |
| 4. In-batch negatives, logQ, repeated titles | `two_tower.in_batch_loss` | `part3_two_tower.py`, `part3_choice_model.py` | `test_algorithms.py`, `test_training.py` |
| 4. Sampling probability from a stream | `two_tower.StreamingFrequency` | `part3_two_tower.py` | `test_algorithms.py` |
| 5. LambdaRank with request groups | `ranking` | `part3_ranking.py` | `test_training.py`, `test_no_leakage.py` |
| 6. New titles, new members, exploration | `cold_start` | `part3_cold_start.py` | `test_training.py` |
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

## One rule that differs from the article on purpose

Part 4, Section 3 merges Toby's Tuesday and Wednesday sittings of Mystery A into one token, and `tokenize` does the same. The models use tokens that close at the end of each request (`merge_log(..., within_request=True)`). A token that spans two visits has not ended when the second visit begins, so the first visit would vanish from the inputs exactly when the member is about to resume the title. `test_model_inputs_do_not_reveal_a_resume` checks this.

## What is not covered

* Part 4, Section 3: sparse attention for histories of thousands of events.
* Part 4, Section 7: the reinforcement learning step of OneRec.
* Part 5, Section 3: conversational recommendation.
* Part 5, Section 7: GenPage, one model for the whole page.

## Where the code is simpler than the systems in the articles

| System | What is different here |
|---|---|
| Netflix foundation model | 0.2M parameters instead of about 1B, and a full softmax over 1,000 titles. The age-dependent mix is a gate with two parameters instead of an attention layer, and it starts with the shape that it is supposed to have. |
| TIGER | Residual k-means instead of a residual-quantized autoencoder, and a decoder-only transformer instead of an encoder-decoder. New titles get an equal share of their prefix, where TIGER admits them with a separate rule. |
| GenRec | The default backbone has about 0.1M parameters and is trained from scratch on Heron text, so it has no outside knowledge. `HFBackbone` reads the prompts with a pretrained model and trains only a ranking head. It was tested with a small, randomly initialized network, and no pretrained weights were run. |
| Sharma et al. (2015) | The shock-based estimator follows the idea of the paper on simulated logs with a known answer. It is not a replication on Amazon data. |
