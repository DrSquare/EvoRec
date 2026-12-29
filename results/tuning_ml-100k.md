# Validation results, ml-100k

NDCG@10, Recall@10, and MRR on the validation period.

| model | settings | ndcg | recall | mrr |
|---|---|---|---|---|
| popularity | window_days=3 | 0.0443 | 0.0375 | 0.0805 |
| popularity | window_days=7 | 0.0561 | 0.0553 | 0.1133 |
| popularity | window_days=14 | 0.0588 | 0.0619 | 0.1262 |
| popularity | window_days=None | 0.0747 | 0.0726 | 0.1686 |
| item CF | n_neighbors=50, shrinkage=10 | 0.1550 | 0.1634 | 0.2791 |
| item CF | n_neighbors=50, shrinkage=50 | 0.1502 | 0.1589 | 0.2787 |
| item CF | n_neighbors=200, shrinkage=10 | 0.1517 | 0.1606 | 0.2714 |
| item CF | n_neighbors=200, shrinkage=50 | 0.1400 | 0.1474 | 0.2605 |
| implicit MF | n_factors=16, l2=5 | 0.1397 | 0.1477 | 0.2540 |
| implicit MF | n_factors=16, l2=20 | 0.1422 | 0.1530 | 0.2491 |
| implicit MF | n_factors=32, l2=5 | 0.1421 | 0.1521 | 0.2538 |
| implicit MF | n_factors=32, l2=20 | 0.1498 | 0.1633 | 0.2622 |
| BPR | n_factors=16, l2=0.01 | 0.1203 | 0.1317 | 0.2302 |
| BPR | n_factors=16, l2=0.03 | 0.1209 | 0.1306 | 0.2331 |
| BPR | n_factors=64, l2=0.01 | 0.1279 | 0.1372 | 0.2312 |
| BPR | n_factors=64, l2=0.03 | 0.1196 | 0.1323 | 0.2185 |
| two-tower | epochs=3, temperature=0.1 | 0.1765 | 0.1826 | 0.3125 |
| two-tower | epochs=3, temperature=0.2 | 0.1732 | 0.1755 | 0.3088 |
| two-tower | epochs=10, temperature=0.1 | 0.1576 | 0.1657 | 0.2830 |
| two-tower | epochs=10, temperature=0.2 | 0.1697 | 0.1755 | 0.3071 |
| event model | epochs=20, half_life=None | 0.1337 | 0.1407 | 0.2503 |
| event model | epochs=20, half_life=24.0 | 0.1122 | 0.1092 | 0.2270 |
| event model | epochs=40, half_life=None | 0.1646 | 0.1786 | 0.2910 |
| event model | epochs=40, half_life=24.0 | 0.1365 | 0.1323 | 0.2603 |
| semantic IDs | epochs=15, n_codes=16 | 0.0978 | 0.0977 | 0.2055 |
| semantic IDs | epochs=15, n_codes=32 | 0.1098 | 0.1082 | 0.2289 |
| semantic IDs | epochs=30, n_codes=16 | 0.1424 | 0.1524 | 0.2628 |
| semantic IDs | epochs=30, n_codes=32 | 0.1304 | 0.1371 | 0.2461 |
| LLM ranker | phase1_epochs=0, phase2_epochs=12 | 0.1384 | 0.1449 | 0.2620 |
| LLM ranker | phase1_epochs=0, phase2_epochs=24 | 0.1538 | 0.1544 | 0.2911 |
| LLM ranker | phase1_epochs=4, phase2_epochs=12 | 0.1389 | 0.1457 | 0.2656 |
| LLM ranker | phase1_epochs=4, phase2_epochs=24 | 0.1593 | 0.1654 | 0.2899 |
