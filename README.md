# Two-stage recommender

A two-stage movie recommender: retrieval, ranking and re-ranking, tested on a time split and served by an API.

[![ci](https://github.com/MAJIIDMN/recommender-system-e2e/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/recommender-system-e2e/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Usage](#usage) · [Limitations](#limitations) · [Design](docs/DESIGN.md) · [Model card](docs/MODEL_CARD.md)

![Two charts. Left: recall by list depth from 10 to 500. The ranked pool of four retrievers stays above every single retriever up to 300 items, where its line ends. Right: nDCG@10 against genre distance for MMR and the genre cap. Accuracy stays nearly flat at first and falls faster beyond a genre distance of about 0.77.](docs/images/results.png)

On MovieLens 1M the full chain reaches an nDCG@10 of 0.262, against 0.237 for the best single method and 0.212 for a plain popularity list. The API answers with a p95 of 5.8 ms for one client on a laptop.

## Why

Two-stage recommenders are described often and tested carelessly. A random split leaks the future into training. A ranker scored only on candidate sets that contain the answer hides what retrieval missed. The popularity list, which is hard to beat, goes missing from the table.

This repository builds the whole chain with those checks in place, small enough to retrain on a laptop. Every stage has a plain baseline next to it, and a stage is swapped by changing its name in a YAML file.

## Quick start

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and `make`.

```bash
git clone https://github.com/MAJIIDMN/recommender-system-e2e.git
cd recommender-system-e2e
make setup
make data train
uv run recsys recommend 1 --k 5
```

`make data` downloads MovieLens 1M (5.9 MB) from GroupLens and checks its MD5. `make train` takes a few minutes on 2 CPUs. The last command prints:

```text
user 1, personal, model v0001
  1. Silence of the Lambs, The (1991)  [Drama, Thriller]
  2. Star Wars: Episode V - The Empire Strikes Back (1980)  [Action, Adventure, Drama, Sci-Fi, War]
  3. American Beauty (1999)  [Comedy, Drama]
  4. Shawshank Redemption, The (1994)  [Drama]
  5. Forrest Gump (1994)  [Comedy, Romance, War]
```

Without network access, `make smoke` runs evaluation, training and a load test on synthetic data instead.

## Results

`make eval` trains on the first 90% of the ratings in time order and scores the rest: 1,157 users with earlier likes, 2000-12-29 to 2003-02-28, 44.9 likes each on average. Settings were chosen on the 10% before that.

| System | Recall@100 | nDCG@10 (95% interval) | MAP@10 | HitRate@10 | Coverage | Diversity |
|---|---|---|---|---|---|---|
| Popularity, all time | 0.284 | 0.212 (0.198 to 0.226) | 0.129 | 0.634 | 3.6% | 0.681 |
| Popularity, last 30 days | 0.300 | 0.221 (0.207 to 0.235) | 0.133 | 0.660 | 3.3% | 0.663 |
| Item co-occurrence | 0.294 | 0.237 (0.223 to 0.252) | 0.148 | 0.639 | 6.1% | 0.699 |
| ALS | 0.327 | 0.227 (0.213 to 0.240) | 0.132 | 0.676 | 16.8% | 0.664 |
| Two-tower | 0.289 | 0.219 (0.205 to 0.233) | 0.130 | 0.649 | 8.0% | 0.646 |
| Four retrievers merged | 0.328 | 0.244 (0.230 to 0.259) | 0.148 | 0.683 | 6.5% | 0.699 |
| + LambdaRank | 0.381 | 0.265 (0.252 to 0.278) | 0.153 | 0.782 | 5.5% | 0.709 |
| + genre cap | n/a | 0.262 (0.249 to 0.276) | 0.152 | 0.776 | 6.1% | 0.774 |

Coverage is the share of the 3,883 movies that appears in anyone's top 10. Diversity is the mean genre distance inside a list. The genre cap only builds the final ten, so it has no recall at 100.

- **The ranker earns its place.** It adds 0.028 nDCG@10 over co-occurrence (95% interval 0.016 to 0.041, same users).
- **The two-tower model does not win.** It trails co-occurrence and ALS here. With this few likes per movie, the simpler models hold up well.
- **Variety costs a little.** The genre cap lowers nDCG@10 by 0.003 and raises the genre distance from 0.709 to 0.774.
- **Retrieval sets the ceiling.** The merged pool of about 360 movies contains 63% of what users went on to like. The ranker cannot recover the rest.

### Users and items without a past

| Case | Result |
|---|---|
| 599 new users, validation window | Popular in 30 days: nDCG@10 0.311. In the genres they name: 0.318 |
| 31 new users, test window | 0.369 and 0.352. Naming genres did not help this small group, and all-time popularity did best (0.385) |
| Movies with their likes hidden | The two-tower finds them in the top 100 for 2.3% of the likes, against 32.5% when the likes are known. Plain genre overlap finds 5.6% |

A new user's first five likes stand in for the genres they would name. All tables, depths and re-ranker settings are in the reports for the [test window](reports/ml-1m/results.md) and the [validation window](reports/ml-1m-val/results.md).

### Serving

`make serve-bench` starts the API and sends 1,000 requests per row. Client and server shared a laptop (Intel Core i7-10510U, 4 cores, 8 threads) that was not idle: the load average was 2.4 before the start.

| Clients | p50 | p95 | p99 | Requests/s |
|---|---|---|---|---|
| 1 | 4.9 ms | 5.8 ms | 6.0 ms | 200 |
| 4 | 16.5 ms | 20.5 ms | 22.5 ms | 239 |
| 16 | 81.2 ms | 119.9 ms | 144.8 ms | 188 |

One process handles about 190 to 240 requests per second, and more clients mostly wait longer. Approximate search does not help at this catalogue size: [reports/ml-1m/serving.md](reports/ml-1m/serving.md) compares it with exact search.

## How it works

```mermaid
flowchart LR
  U[user] --> Q{any likes<br/>yet?}
  Q -->|no| N[popular in<br/>named genres]
  Q -->|yes| P[popularity]
  Q -->|yes| C[co-occurrence]
  Q -->|yes| A[ALS]
  Q -->|yes| T[two-tower]
  P --> M[merged pool<br/>about 360 movies]
  C --> M
  A --> M
  T --> M
  M --> R[LambdaRank<br/>22 features]
  R --> G[genre cap]
  G --> L[top 10]
  N --> L
```

- **Retrieval** takes 200 unseen movies from each of four sources and merges them by reciprocal rank. The two-tower network is written in numpy, and a test checks its gradients against finite differences.
- **Ranking** uses the retrieval scores plus user, movie and recency features. Its labels come from windows that start after the data the retrievers saw.
- **Re-ranking** allows at most four movies per genre. MMR is available too.
- **Time** is enforced by the types. A stage receives a `History`, and building one with later events is an error.

[docs/DESIGN.md](docs/DESIGN.md) has the interfaces, the failure modes and ten decision records.

## Usage

### Serve recommendations

```bash
make serve
```

```bash
curl -s '127.0.0.1:8000/recommend?user_id=1&k=2'
curl -s '127.0.0.1:8000/recommend?user_id=999999&k=2&genres=Horror&genres=Sci-Fi'
```

```text
{"user_id":1,"strategy":"personal","model_version":"v0001","items":[{"item_id":593,"title":"Silence of the Lambs, The (1991)","genres":["Drama","Thriller"]},{"item_id":1196,"title":"Star Wars: Episode V - The Empire Strikes Back (1980)","genres":["Action","Adventure","Drama","Sci-Fi","War"]}]}
{"user_id":999999,"strategy":"popular_in_genres","model_version":"v0001","items":[{"item_id":750,"title":"Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963)","genres":["Sci-Fi","War"]},{"item_id":1196,"title":"Star Wars: Episode V - The Empire Strikes Back (1980)","genres":["Action","Adventure","Drama","Sci-Fi","War"]}]}
```

`strategy` says how the list was made: `personal`, `popular` or `popular_in_genres`. `GET /healthz` names the model in use, and interactive docs are at `/docs`.

### Swap a stage

Stages and their settings live in [configs/ml-1m.yaml](configs/ml-1m.yaml). Override any of them with `-o`, and use the validation window while you compare:

```bash
uv run recsys eval --moment val -o 'reranker={impl: mmr, params: {relevance: 0.7}}'
```

| Setting | Default | Choices |
|---|---|---|
| `retrieval.sources` | all four | `popularity`, `item_cf`, `als`, `two_tower` |
| `ranker` | `lambdarank` | `lambdarank`, `retrieval_order` |
| `reranker` | `genre_cap` | `none`, `mmr`, `genre_cap` |
| `split.val_from`, `split.test_from` | 0.8, 0.9 | Shares of the ratings in time order |
| `positive_rating` | 4 | Lowest rating that counts as a like |

To add your own, write a class with the methods from [stages.py](src/recsys/core/stages.py), decorate it with `@register("retriever", "my_name")` and list its module in [registry.py](src/recsys/core/registry.py).

### Go back to an older model

Each `make train` adds a folder under `models/`. `uv run recsys activate v0001` makes an older one current, and the server uses it after a restart.

## Limitations

- **Offline numbers only.** They count ratings people gave anyway. A good movie nobody rated counts as a miss, and no A/B test was run.
- **One dataset, one split, one seed.** The intervals cover the choice of users and nothing else.
- **An unusual dataset.** 70% of the users gave all their ratings within one week, so few return after the cut. The test window spans two years without retraining.
- **Popular movies dominate.** All top 10 lists together show about 6% of the catalogue.
- **New movies are rarely shown.** Genre and decade say too little to place them well.
- **Fairness is unchecked.** The demographic columns are not used, which does not prove equal quality for all groups.
- **No authentication.** The API binds to localhost, and a new rating has no effect until the next training.
- **Research use.** MovieLens forbids commercial use without permission, and that covers models trained on it.

## Roadmap

- [x] Time split, baselines, metrics
- [x] ALS and two-tower retrieval, exact and HNSW search
- [x] LambdaRank, MMR and genre cap, cold start
- [x] API, model versions, load test
- [ ] A sequential model such as SASRec as a fifth retriever
- [ ] MovieLens 32M
- [ ] A/B test simulation with a power analysis
- [ ] Experiment tracking with MLflow
- [ ] Redis features and Docker Compose

## Development

```bash
make lint test    # ruff and pytest, offline
make figure       # redraw the chart (installs matplotlib)
```

| Folder | Content |
|---|---|
| `src/recsys/` | The package: `core`, `data`, `retrieval`, `ranking`, `rerank`, `evaluation` |
| `configs/` | MovieLens and smoke settings |
| `reports/` | Committed results for the test and validation windows |
| `docs/` | Design, model card, decision records |

## License

Code: [MIT](LICENSE). Data: MovieLens 1M by GroupLens, under its own terms. They are summarised in [data/README.md](data/README.md) with the citation (Harper and Konstan, 2015).
