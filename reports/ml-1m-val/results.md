# Results: ml-1m, val window

492 users with a past, 2000-12-02 to 2000-12-29, 25.7 likes each on average. The models know 800,164 earlier ratings. A further 611 users had no like before the window and are scored under [New users](#new-users).

## Top 10

| System | nDCG@10 (95% interval) | MAP@10 | HitRate@10 | Coverage | Diversity | Novelty |
| --- | --- | --- | --- | --- | --- | --- |
| popularity | 0.126 (0.108 to 0.145) | 0.072 | 0.421 | 3.1% | 0.681 | 1.75 |
| popularity (days=30) | 0.126 (0.108 to 0.144) | 0.072 | 0.411 | 3.0% | 0.666 | 1.78 |
| item_cf | 0.143 (0.124 to 0.163) | 0.084 | 0.425 | 4.5% | 0.698 | 2.02 |
| als | 0.130 (0.113 to 0.147) | 0.071 | 0.449 | 14.6% | 0.671 | 2.75 |
| two_tower | 0.138 (0.119 to 0.157) | 0.081 | 0.429 | 6.3% | 0.649 | 2.09 |
| pool, fused order | 0.142 (0.123 to 0.162) | 0.083 | 0.445 | 5.1% | 0.707 | 2.01 |
| pool + ranker | 0.181 (0.162 to 0.203) | 0.105 | 0.581 | 4.4% | 0.688 | 2.49 |
| pool + ranker + genre_cap | 0.183 (0.164 to 0.205) | 0.106 | 0.591 | 5.0% | 0.772 | 2.49 |

Coverage is the share of the catalogue shown to anyone. Diversity is the mean genre distance inside a list. Novelty is the mean -log2 share of users who like an item.

### Paired differences in nDCG@10

| System | Compared with | Difference | 95% interval |
| --- | --- | --- | --- |
| pool + ranker | item_cf | +0.0384 | +0.0186 to +0.0586 |
| pool + ranker | pool, fused order | +0.0391 | +0.0216 to +0.0583 |
| pool + ranker + genre_cap | pool + ranker | +0.0019 | -0.0034 to +0.0075 |

## Retrieval: recall by depth

| Retriever | @10 | @20 | @50 | @100 | @200 | @300 | @500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| popularity | 0.048 | 0.084 | 0.190 | 0.296 | 0.426 | 0.514 | 0.651 |
| popularity (days=30) | 0.053 | 0.098 | 0.226 | 0.344 | 0.464 | 0.551 | 0.687 |
| item_cf | 0.059 | 0.089 | 0.155 | 0.269 | 0.425 | 0.520 | 0.654 |
| als | 0.069 | 0.110 | 0.229 | 0.337 | 0.472 | 0.571 | 0.697 |
| two_tower | 0.054 | 0.105 | 0.198 | 0.313 | 0.461 | 0.551 | 0.664 |
| pool, fused order | 0.059 | 0.108 | 0.219 | 0.344 | 0.502 | 0.598 | 0.638 |
| pool + ranker | 0.139 | 0.213 | 0.308 | 0.419 | 0.537 | 0.614 | 0.638 |

The pool holds 360 candidates per user on average, so its recall stops growing there.

## Accuracy against variety

| Re-ranker | nDCG@10 | Diversity | Coverage | Novelty |
| --- | --- | --- | --- | --- |
| mmr, relevance 1.0 | 0.1813 | 0.688 | 4.4% | 2.49 |
| mmr, relevance 0.95 | 0.1827 | 0.695 | 4.4% | 2.48 |
| mmr, relevance 0.9 | 0.1824 | 0.703 | 4.4% | 2.48 |
| mmr, relevance 0.8 | 0.1838 | 0.721 | 4.5% | 2.45 |
| mmr, relevance 0.7 | 0.1816 | 0.742 | 4.7% | 2.44 |
| mmr, relevance 0.5 | 0.1719 | 0.795 | 5.3% | 2.44 |
| mmr, relevance 0.3 | 0.1575 | 0.830 | 5.8% | 2.49 |
| genre_cap, limit 6 | 0.1816 | 0.709 | 4.4% | 2.49 |
| genre_cap, limit 4 | 0.1832 | 0.772 | 5.0% | 2.49 |
| genre_cap, limit 3 | 0.1751 | 0.818 | 5.7% | 2.54 |

## New users

599 users. Their first five likes stand in for a sign-up form, and the lists are scored on the likes after those.

| List | nDCG@10 | HitRate@10 |
| --- | --- | --- |
| popular, all time | 0.314 | 0.778 |
| popular, 30 days | 0.311 | 0.755 |
| popular, 30 days, named genres | 0.318 | 0.805 |

## New items

Percentile is where a liked new item lands among all new items. Guessing gives 0.5.

| Case | Size | Placed by | Percentile | Recall@100 |
| --- | --- | --- | --- | --- |
| Never liked before the window | 414 items, 10 likes | als | 0.640 | 0.100 |
| Never liked before the window | 414 items, 10 likes | two_tower | 0.496 | 0.000 |
| Never liked before the window | 414 items, 10 likes | genre overlap only | 0.625 | 0.000 |
| Hidden from training | 346 items, 1422 likes | als | 0.635 | 0.003 |
| Hidden from training | 346 items, 1422 likes | two_tower | 0.674 | 0.023 |
| Hidden from training | 346 items, 1422 likes | genre overlap only | 0.579 | 0.031 |
| The same hidden items, likes included | 346 items, 1422 likes | als | 0.772 | 0.253 |
| The same hidden items, likes included | 346 items, 1422 likes | two_tower | 0.848 | 0.319 |
| The same hidden items, likes included | 346 items, 1422 likes | genre overlap only | 0.582 | 0.029 |

## What the ranker uses

| Feature | Share of gain |
| --- | --- |
| `popularity_0_score` | 16.0% |
| `fused` | 15.4% |
| `item_age_years` | 14.3% |
| `popularity_0_rank` | 11.8% |
| `als_2_score` | 10.0% |
| `user_idle_days` | 5.5% |
| `item_trend` | 4.3% |
| `item_cf_1_rank` | 3.4% |
| `item_recent_share` | 3.2% |
| `als_2_rank` | 2.6% |

## Cost

Training took 239 s and the whole evaluation 285 s. Peak memory was 262 MB.
