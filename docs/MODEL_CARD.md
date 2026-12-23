# Model card: two-stage movie recommender

## Summary

| | |
|---|---|
| Task | Pick 10 movies a user has not rated and will like |
| Retrieval | Popularity of the last 30 days, item co-occurrence, ALS (32 factors), two-tower network (32 dimensions). 200 candidates each |
| Ranking | LightGBM LambdaRank, 100 trees with 5 leaves, 22 features |
| Re-ranking | At most 4 movies per genre |
| Settings | [configs/ml-1m.yaml](../configs/ml-1m.yaml), seed 0 |
| License | Code MIT. The trained model derives from MovieLens 1M and follows its terms: research use, no redistribution |

No trained model is published. `make train` builds one in a few minutes.

## Training data

MovieLens 1M: 1,000,209 ratings by 6,040 users who joined in 2000. A rating of 4 or 5 counts as a like (57.5%). The source, terms and citation are in [data/README.md](../data/README.md).

Known biases:

- GroupLens kept only users with at least 20 ratings, so light users are missing.
- People chose what to rate on MovieLens, a site that recommends movies. Its suggestions shaped the data.
- The newest movies are from 2000.

Gender, age, occupation and zip code are in the dataset and are not used ([ADR 0006](adr/0006-leave-out-demographics.md)).

## Training procedure

- The retrievers see all ratings before a cut-off. The ranker learns from four windows before it, with the retrievers refitted for each window.
- Hardware: 2 virtual CPUs, 836 MB of memory, no GPU.
- `make train` fits on all ratings, which adds the test window as a fifth label window. That model has no held-out score. The numbers below belong to the model fitted before 2000-12-29.

## Evaluation

1,157 users with earlier likes, on their ratings from 2000-12-29 to 2003-02-28.

| System | nDCG@10 (95% interval) | HitRate@10 |
|---|---|---|
| Popularity, all time | 0.212 (0.198 to 0.226) | 0.634 |
| Item co-occurrence, the best baseline | 0.237 (0.223 to 0.252) | 0.639 |
| Pool + ranker | 0.265 (0.252 to 0.278) | 0.782 |
| Pool + ranker + genre cap | 0.262 (0.249 to 0.276) | 0.776 |

All systems, recall by depth, and new users and items: [reports/ml-1m/results.md](../reports/ml-1m/results.md).

A second run on a laptop with 8 CPU threads gave the same tables, apart from cost. In `metrics.json`, a few new-item values changed after the third decimal, because the BLAS thread count decides how near-ties are rounded. `OPENBLAS_NUM_THREADS=2` gave the committed values on that laptop.

Serving speed, with the machine it was measured on: [reports/ml-1m/serving.md](../reports/ml-1m/serving.md).

The intervals come from resampling users. They do not cover other seeds, other cut-off dates or other datasets.

## Intended use

Learning how a two-stage recommender is built and tested, and comparing retrieval or ranking ideas on a fixed split.

## Out of scope

- Commercial use of a model trained on MovieLens, which its terms forbid without permission.
- Decisions about people. The model only orders movies.
- Current movies. The newest one in the data is from 2000.

## Limitations and risks

- **It favours what is already popular.** All lists together show 6.1% of the catalogue. Used on real traffic it would reinforce its own choices.
- **New movies stay hidden.** When likes are withheld from a movie, the two-tower model finds it in the top 100 for 2.3% of the likes, against 32.5% with them. Plain genre overlap finds 5.6%, although it places them lower on average.
- **New users get popular movies.** Naming genres helped slightly on 599 new users in the validation window and did not help the 31 in the test window.
- **Models are not updated inside the test window**, which spans two years. Real use would retrain, so the scores may differ.
- **Quality per group is unknown.** Nobody has checked whether some users get worse lists.

## How to use

```bash
make train
uv run recsys recommend 1 --k 5
```

```python
from pathlib import Path

from recsys import bundle

model = bundle.load(Path("models"))
found = model.recommender.recommend(model.row_of(1), k=5)
print(found.strategy, [model.recommender.history.catalogue.titles[i] for i in found.items])
```
