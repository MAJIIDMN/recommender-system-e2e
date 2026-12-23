# Data

| | |
|---|---|
| Dataset | MovieLens 1M |
| Source | GroupLens, <https://grouplens.org/datasets/movielens/1m/> |
| File | `ml-1m.zip`, 5.9 MB, MD5 `c4d9eecfca2ab87c1945afe126590906` (published by GroupLens) |
| Size | 1,000,209 ratings by 6,040 users on 3,706 of 3,883 listed movies, 2000-04-25 to 2003-02-28 |
| Accessed | 2026-12-23 |
| Citation | F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4, Article 19. <https://doi.org/10.1145/2827872> |

## Terms

The README inside the zip allows research use and asks for the citation above. It forbids redistribution without separate permission, and commercial or revenue-bearing use without permission from GroupLens. This repository therefore contains no MovieLens rows. Models trained on the data stay on your machine too (`models/` is git-ignored).

## Get it

```bash
make data                                      # download from GroupLens
uv run recsys data --from ~/Downloads/ml-1m.zip   # or use a copy you already have
```

Both ways check the MD5 before the file lands in `data/raw/`.

## What the project reads

| File | Used | Not used |
|---|---|---|
| `ratings.dat` | user, movie, rating, timestamp | |
| `movies.dat` | id, title, release year from the title, genres | |
| `users.dat` | nothing | gender, age, occupation, zip code |

A rating of 4 or 5 counts as a like. All ratings, including low ones, mark a movie as seen.

## Synthetic data

Tests and `make smoke` use `src/recsys/data/synthetic.py`: users with two favourite genres, items with power-law popularity, late sign-ups and late releases. It is generated from a seed and is not derived from MovieLens. Its scores say nothing about real recommendation quality.
