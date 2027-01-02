# What I found when I ran the code

The articles explain the methods, and this page reports what happened when I ran them on one holdout. Please note that Heron and the marketplace are simulated, so these numbers describe the simulator as much as the methods. Each section names the script that reproduces it. The tables are in [`results/`](../results).

## 1. Does a newer model win?

Figure 1 below compares the models when one list per member is computed at a cutoff and then used for the whole test period (`benchmark.py`).

![Figure 1. NDCG@10 of nine recommenders on two data sets](../results/figures/benchmark.png)

Figure 1. Batch lists on the same holdout. Settings were chosen on a validation period, with a grid of four settings per model. Ties within 0.001 went to the simpler setting.

On MovieLens-100K, the event model (0.160) and the two-tower model (0.157) are better than item-to-item filtering (0.137), and the paired intervals exclude zero. On Heron, item-to-item filtering, a method from 2003, ties with the event model (0.214 versus 0.216). The best score there (0.235) belongs to item-to-item filtering plus one rule: put the next episode of the member's last title first. This is the reason that Part 2 asks for a tuned simple baseline in every benchmark.

What if the list is computed when Toby opens the app? Then the model can read his latest events, which is what an event model is made for. Figure 2 below shows this case.

![Figure 2. MRR with fresh lists, split by the kind of play](../results/figures/fresh_lists.png)

Figure 2. Fresh lists on three simulated Heron logs, split by the kind of play.

On all plays, the event model has an MRR of 0.171, and item-to-item filtering reaches 0.117. Where does this gain come from? All of it comes from next episodes, which are 8.3% of the plays. On all other plays, the event model scores 0.102 and item-to-item filtering 0.113. The rule from Part 1 ("Continue watching" needs no machine learning) reaches 0.180, and it is better than the event model on each of the three logs.

Heron members watch series in order because I programmed them that way, so the lesson is about the evaluation. Before you credit a sequence model with understanding taste, split the test plays by what a rule could have found.

## 2. Where the event model did help

Part 5 suggests adding a foundation model to an existing ranker as one more feature. On Heron, this worked better than replacing the ranker (`part5_adoption_path.py --worlds 3`). On random slates from three logs, the score of the event model raised the NDCG@10 of a LambdaRank model from 0.477 to 0.490 (gain 0.013, 95% interval 0.006 to 0.022), and the event model alone scored 0.449. Part of any such gain can come from fresh history alone, so I also added an item-to-item score that reads the same events. It raised the score by 0.006 (−0.000 to 0.012), and the event model added another 0.013 (0.005 to 0.021) on top of it.

The event model can also rank new titles from their metadata. Its Recall@10 for titles without a play in training was 0.157 with batch lists. The two-tower model, which reads the same metadata, reached 0.134, and item-to-item filtering is at zero by construction.

## 3. The objective and the cache age

Part 4 reports that Netflix improved cached lists by training on several future titles instead of the next one. Figure 3 below repeats the idea on Heron (`part4_cache_age.py --worlds 3`).

![Figure 3. MRR by the age of the cached list](../results/figures/cache_age.png)

Figure 3. MRR of the next new title by the age of the cached list, on three simulated logs. The models are trained once, and scoring starts 48 hours later, so that no list is older than its model. Bands are 95% intervals that resample members.

I could not reproduce the gain. With fresh lists, a half-life of 12 hours is worse than the next-title objective by 0.013. The gap shrinks with the age of the cache, and at 48 hours it is 0.0018 (95% interval 0.0003 to 0.0034). A half-life of 48 hours is worse at every age. The direction agrees with the Netflix post, and the win does not. Please note that my target is the next new title, while Netflix evaluated three tasks of its own.

My first run did show a small win at 48 hours. It went away when I corrected the evaluation, by leaving out the plays that the player started by itself and by letting the model see plays that had started but not ended. Two more logs did not bring it back.

## 4. The logQ correction and repeated titles

The logQ correction decides what a two-tower model estimates (`part3_two_tower.py`). With it, the score follows the probability of a play. Without it, the score follows lift, i.e., the probability divided by popularity, and NDCG@10 falls from 0.188 to 0.060. Adding T × log q back at serving time restores it to 0.199, but Recall@10 for new titles falls from 0.113 to zero, because a title without plays has the smallest q. Choice modelers will recognize the first part: the sampling rule only moves the popularity term.

What should we do with a title that fills several columns of a batch? Part 3 says that the answer depends on the definition of q, and the code agrees. If q is the share of plays, every copy stays. In a simulation with a true coefficient of 1.50, keeping the copies gives 1.500 and masking them gives 1.523 (`part3_choice_model.py`). If q is the probability that the title is in the batch, as in the stream estimator of Yi et al. (2019), each title gets one column. This pairing reaches an NDCG@10 of 0.195. With all columns kept, the same estimator reaches 0.151.

Uniform negatives (Yang et al., 2020) changed little here, with an NDCG@10 of 0.193 and a recall on new titles of 0.075. Two seeds of the plain model give 0.188 and 0.201 for the first number, and 0.113 and 0.086 for the second, so I read this as noise. The draws must leave out titles that were not released yet. In my first version they did not, and recall on new titles fell to 0.000.

## 5. Six smaller results

(1) A Semantic ID does not help a new title by itself (`part4_semantic_ids.py`). The model knows the shared prefix, but the last digit is new. Recall on new titles was exactly zero until I handled that digit separately, and then it was 0.027.

(2) Three model sizes say little about a ceiling (`part4_scaling.py`). From my three smallest models, the estimated ceiling was 0.277, and the 95% interval ran from 0.174 to no upper limit. Five sizes gave 0.159 (0.153 to 0.166).

(3) Position bias alone earns an NDCG@10 of 0.53 (`part3_ranking.py`). On slates that Heron ordered at random, the logged order scores 0.53 and a new random order scores 0.24, because members play what sits at the top.

(4) Request groups made no measurable difference to the ranker. LambdaRank scores 0.469 on random slates, and a classifier on pooled rows scores 0.460 (difference 0.009, 95% interval −0.004 to 0.020). The 717 random slates with a play are too few to separate them.

(5) The plays that a dashboard credits to a page say little about personalization (`part5_causal.py`). On Heron, the personalized home page is credited with 24.1 plays per member. A holdout group that only sees popular titles credits 22.2 plays to its home page. Personalization itself added 2.8 plays per member in total (95% interval 0.9 to 4.8), and I only know this because of the holdout.

(6) Several ideas from Parts 4 and 5 made no measurable difference here: watch time as an input, request-time features, event weights, the auxiliary genre target, the reward-based selection step, and Phase 1 of the LLM-style ranker. Most of these differences are no larger than the one between two training seeds of the same model. At this scale, a null result says little about a model with 1 billion parameters.

## 6. Four places where the articles and the code do not fully agree

I list these so that you do not have to find them yourself.

(1) Part 4, Section 3 merges Toby's two sittings of Mystery A into one token across two days, and `tokenize` does the same. The trained models close a token at the end of each request, for a reason that [`article_map.md`](article_map.md#one-rule-that-differs-from-the-article-on-purpose) explains.

(2) Part 4, Section 5 says that a new title inherits what the model knows about its prefix. In the code this needed one more step, as in Section 5, item (1) above.

(3) Part 4, Section 6 presents multi-token training as the fix for cached lists. It did not beat the next-title objective here (Section 3 above).

(4) Part 6, Section 3 reports that fewer unique IDs gave better search at Shopify. In the simulated marketplace, unique IDs won (Section 7 below).

## 7. One model for search and recommendation (Part 6)

[`part6_generative_discovery.py`](../examples/part6_generative_discovery.py) runs the pieces of Part 6 on a simulated marketplace: 900 products, 2,419 listings from 150 merchants, three markets with their own valid catalogs, and 2,500 buyers whose sessions start with a query half of the time. A rule on product type and attributes stands in for the LLM judge, and OneDCG@10 follows the definition in the report. The generator is a two-layer transformer with about 0.1M parameters, with an autoregressive (AR) head and a multi-token prediction (MTP) head on one backbone. All numbers below come from one simulated world, and [`results/part6_generative_discovery.md`](../results/part6_generative_discovery.md) has the full tables.

(1) What hurts a tokenizer is merging different products. With 3 levels of 16 codes, 58.8% of listings shared an ID with a different product, and search scored a OneDCG@10 of 0.340. With 32 codes per level, that share fell to 8.5%, near-duplicate listings still shared their IDs (36.5% unique), and the score rose to 0.390. Shopify found that fewer unique IDs gave better search, and I could not reproduce that part: adding a counter digit to the 32-code IDs, which makes every ID unique, raised the score to 0.443. In this simulator, the listings of one product are numbered consecutively, so the counter tells the model which product it is. Please check what your last digit encodes before you credit or blame uniqueness.

(2) Joint-probability resolution gave no gain here. Recall@50 for next-week purchases was 0.175 with the joint rule and 0.174 with one product per ID (difference +0.002, 95% interval −0.019 to +0.025). Shopify's +15.8% came with 200 beam IDs for 50 slots, while this example decodes 50 IDs for 50 slots, so one product per ID already fills the list.

(3) History compression and discovery streams did not change discovery recall (0.125 for both, difference +0.000, −0.023 to +0.027), although the streams added 14,808 examples: 6,099 first purchases of a product, 5,579 from a new merchant, and 3,130 in a new category. A purchase counts as a discovery if the buyer had no event with it before that session, because a click in the same session usually comes just before the purchase. Overall Recall@50 was 0.176 with raw histories and 0.175 with the new mix. On this log, 35% of sessions return to a product touched before, so recent engagement alone reaches a Recall@50 of 0.364, twice the generator's.

(4) Multi-token decoding lost nothing here. With beam 20, MTP scored 0.382 against 0.377 for AR (+0.005, 0.001 to 0.010), in one pass instead of three (median 1.0 ms versus 2.7 ms on a CPU). Re-scoring MTP's candidates with the AR head gave exactly the AR result, which is expected, since the AR head is the only judge of the order. Shopify's MTP was worse on its own, and its ranker is a separate model with information of its own. In this simulator, a two-word query nearly determines all three codes, so treating the codes as independent costs little.

(5) Incremental pool recall puts each generator in context. Removing the SID generator from a pool of four lowered pool recall by 2.9 points, a little less than item-to-item filtering (3.6). Removing recent engagement cost 14.4 points.

(6) Token shares depend on how the examples are cut. Recommendation prompts here hold up to 20 events, so recommendation and discovery examples are 95.7% of the tokens and 74.6% of the loss tokens, while 2-word queries make search 3.0% of the tokens and 18.1% of the loss. Shopify's search sessions carry long queries and profiles, which reverses the picture for search (41.4% and 7.2%).

Most of Shopify's gains did not appear at this scale, and I report that as it is. A simulator shows what its author built in. Here the buyers repeat often and the queries are short, so the Part 6 code is most useful as a set of tools (the index, the two resolution rules, OneDCG, pool recall) to run on your own logs.
