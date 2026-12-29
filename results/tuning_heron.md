# Validation results, heron

NDCG@10, Recall@10, and MRR on the validation period.

| model | settings | ndcg | recall | mrr |
|---|---|---|---|---|
| popularity | window_days=3 | 0.0886 | 0.1076 | 0.1759 |
| popularity | window_days=7 | 0.0883 | 0.1055 | 0.1756 |
| popularity | window_days=14 | 0.0904 | 0.1100 | 0.1779 |
| popularity | window_days=None | 0.0816 | 0.1042 | 0.1589 |
| item CF | n_neighbors=50, shrinkage=10 | 0.2102 | 0.2365 | 0.3471 |
| item CF | n_neighbors=50, shrinkage=50 | 0.2098 | 0.2357 | 0.3515 |
| item CF | n_neighbors=200, shrinkage=10 | 0.2166 | 0.2420 | 0.3608 |
| item CF | n_neighbors=200, shrinkage=50 | 0.2087 | 0.2348 | 0.3501 |
| implicit MF | n_factors=16, l2=5 | 0.2000 | 0.2250 | 0.3365 |
| implicit MF | n_factors=16, l2=20 | 0.2106 | 0.2366 | 0.3512 |
| implicit MF | n_factors=32, l2=5 | 0.1747 | 0.1979 | 0.3024 |
| implicit MF | n_factors=32, l2=20 | 0.2032 | 0.2310 | 0.3400 |
| BPR | n_factors=16, l2=0.01 | 0.1942 | 0.2196 | 0.3291 |
| BPR | n_factors=16, l2=0.03 | 0.2028 | 0.2282 | 0.3417 |
| BPR | n_factors=64, l2=0.01 | 0.2007 | 0.2273 | 0.3416 |
| BPR | n_factors=64, l2=0.03 | 0.2037 | 0.2312 | 0.3415 |
| two-tower | epochs=3, temperature=0.1 | 0.2035 | 0.2280 | 0.3514 |
| two-tower | epochs=3, temperature=0.2 | 0.2036 | 0.2279 | 0.3475 |
| two-tower | epochs=10, temperature=0.1 | 0.1684 | 0.2003 | 0.2829 |
| two-tower | epochs=10, temperature=0.2 | 0.1852 | 0.2166 | 0.3140 |
| event model | epochs=20, half_life=None | 0.2150 | 0.2334 | 0.3713 |
| event model | epochs=20, half_life=24.0 | 0.2160 | 0.2406 | 0.3572 |
| event model | epochs=40, half_life=None | 0.2020 | 0.2204 | 0.3549 |
| event model | epochs=40, half_life=24.0 | 0.2091 | 0.2303 | 0.3539 |
| semantic IDs | epochs=15, n_codes=16 | 0.1714 | 0.1966 | 0.2974 |
| semantic IDs | epochs=15, n_codes=32 | 0.1788 | 0.2035 | 0.3123 |
| semantic IDs | epochs=30, n_codes=16 | 0.1772 | 0.2029 | 0.3053 |
| semantic IDs | epochs=30, n_codes=32 | 0.1870 | 0.2149 | 0.3168 |
| LLM ranker | phase1_epochs=0, phase2_epochs=12 | 0.1964 | 0.2219 | 0.3343 |
| LLM ranker | phase1_epochs=0, phase2_epochs=24 | 0.1967 | 0.2158 | 0.3488 |
| LLM ranker | phase1_epochs=4, phase2_epochs=12 | 0.1862 | 0.2115 | 0.3234 |
| LLM ranker | phase1_epochs=4, phase2_epochs=24 | 0.1852 | 0.2068 | 0.3268 |
