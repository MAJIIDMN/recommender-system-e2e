# Results: ml-1m, test window

1157 users with a past, 2000-12-29 to 2003-02-28, 44.9 likes each on average. The models know 900,188 earlier ratings. A further 31 users had no like before the window and are scored under [New users](#new-users).

## Top 10

| System | nDCG@10 (95% interval) | MAP@10 | HitRate@10 | Coverage | Diversity | Novelty |
| --- | --- | --- | --- | --- | --- | --- |
| popularity | 0.212 (0.198 to 0.226) | 0.129 | 0.634 | 3.6% | 0.681 | 1.72 |
| popularity (days=30) | 0.221 (0.207 to 0.235) | 0.133 | 0.660 | 3.3% | 0.663 | 1.79 |
| item_cf | 0.237 (0.223 to 0.252) | 0.148 | 0.639 | 6.1% | 0.699 | 2.00 |
| als | 0.227 (0.213 to 0.240) | 0.132 | 0.676 | 16.8% | 0.664 | 2.70 |
| two_tower | 0.219 (0.205 to 0.233) | 0.130 | 0.649 | 8.0% | 0.646 | 2.03 |
| pool, fused order | 0.244 (0.230 to 0.259) | 0.148 | 0.683 | 6.5% | 0.699 | 1.98 |
| pool + ranker | 0.265 (0.252 to 0.278) | 0.153 | 0.782 | 5.5% | 0.709 | 2.53 |
| pool + ranker + genre_cap | 0.262 (0.249 to 0.276) | 0.152 | 0.776 | 6.1% | 0.774 | 2.54 |

Coverage is the share of the catalogue shown to anyone. Diversity is the mean genre distance inside a list. Novelty is the mean -log2 share of users who like an item.

### Paired differences in nDCG@10

| System | Compared with | Difference | 95% interval |
| --- | --- | --- | --- |
| pool + ranker | item_cf | +0.0283 | +0.0156 to +0.0410 |
| pool + ranker | pool, fused order | +0.0211 | +0.0094 to +0.0334 |
| pool + ranker + genre_cap | pool + ranker | -0.0030 | -0.0058 to -0.0002 |

## Retrieval: recall by depth

| Retriever | @10 | @20 | @50 | @100 | @200 | @300 | @500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| popularity | 0.057 | 0.093 | 0.181 | 0.284 | 0.412 | 0.512 | 0.639 |
| popularity (days=30) | 0.066 | 0.105 | 0.196 | 0.300 | 0.435 | 0.528 | 0.651 |
| item_cf | 0.062 | 0.102 | 0.188 | 0.294 | 0.434 | 0.526 | 0.654 |
| als | 0.074 | 0.118 | 0.216 | 0.327 | 0.469 | 0.558 | 0.667 |
| two_tower | 0.065 | 0.102 | 0.185 | 0.289 | 0.431 | 0.528 | 0.651 |
| pool, fused order | 0.073 | 0.115 | 0.215 | 0.328 | 0.483 | 0.589 | 0.632 |
| pool + ranker | 0.108 | 0.159 | 0.270 | 0.381 | 0.520 | 0.606 | 0.632 |

The pool holds 360 candidates per user on average, so its recall stops growing there.

## Accuracy against variety

| Re-ranker | nDCG@10 | Diversity | Coverage | Novelty |
| --- | --- | --- | --- | --- |
| mmr, relevance 1.0 | 0.2654 | 0.709 | 5.5% | 2.53 |
| mmr, relevance 0.95 | 0.2644 | 0.716 | 5.5% | 2.52 |
| mmr, relevance 0.9 | 0.2646 | 0.722 | 5.6% | 2.51 |
| mmr, relevance 0.8 | 0.2632 | 0.739 | 5.7% | 2.49 |
| mmr, relevance 0.7 | 0.2619 | 0.757 | 5.9% | 2.48 |
| mmr, relevance 0.5 | 0.2522 | 0.800 | 6.7% | 2.48 |
| mmr, relevance 0.3 | 0.2398 | 0.827 | 7.4% | 2.52 |
| genre_cap, limit 6 | 0.2652 | 0.721 | 5.5% | 2.53 |
| genre_cap, limit 4 | 0.2624 | 0.774 | 6.1% | 2.54 |
| genre_cap, limit 3 | 0.2562 | 0.818 | 6.9% | 2.61 |

## New users

31 users. Their first five likes stand in for a sign-up form, and the lists are scored on the likes after those.

| List | nDCG@10 | HitRate@10 |
| --- | --- | --- |
| popular, all time | 0.385 | 0.903 |
| popular, 30 days | 0.369 | 0.871 |
| popular, 30 days, named genres | 0.352 | 0.806 |

## New items

Percentile is where a liked new item lands among all new items. Guessing gives 0.5.

| Case | Size | Placed by | Percentile | Recall@100 |
| --- | --- | --- | --- | --- |
| Never liked before the window | 392 items, 99 likes | als | 0.604 | 0.040 |
| Never liked before the window | 392 items, 99 likes | two_tower | 0.524 | 0.000 |
| Never liked before the window | 392 items, 99 likes | genre overlap only | 0.623 | 0.040 |
| Hidden from training | 349 items, 6363 likes | als | 0.638 | 0.004 |
| Hidden from training | 349 items, 6363 likes | two_tower | 0.657 | 0.023 |
| Hidden from training | 349 items, 6363 likes | genre overlap only | 0.599 | 0.056 |
| The same hidden items, likes included | 349 items, 6375 likes | als | 0.793 | 0.295 |
| The same hidden items, likes included | 349 items, 6375 likes | two_tower | 0.850 | 0.325 |
| The same hidden items, likes included | 349 items, 6375 likes | genre overlap only | 0.598 | 0.056 |

## What the ranker uses

| Feature | Share of gain |
| --- | --- |
| `fused` | 25.3% |
| `item_age_years` | 19.8% |
| `popularity_0_score` | 8.6% |
| `popularity_0_rank` | 7.7% |
| `als_2_score` | 5.9% |
| `user_idle_days` | 4.9% |
| `item_cf_1_rank` | 4.7% |
| `als_2_rank` | 4.5% |
| `item_known_days` | 3.7% |
| `item_recent_share` | 2.7% |

## Cost

Training took 162 s and the whole evaluation 224 s. Peak memory was 250 MB.
