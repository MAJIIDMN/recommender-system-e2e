# Design

## Problem

A catalogue holds thousands of items and a list has room for ten. Scoring every item with a rich model is too slow at scale, and a model cheap enough to score everything ranks poorly. The common answer is two stages: cheap retrieval of a few hundred candidates, then a careful ranking of those.

Building such a system is easy to get wrong in ways that make the numbers look better. A random split leaks the future. A ranker tested only on candidate sets that contain the answer hides the misses of retrieval. A popularity baseline is left out because it is embarrassingly close. This project builds the full chain and keeps those checks in place.

## Goals

- Every system is scored on the same users, targets and time window, next to plain baselines.
- No stage can see an event from after the moment it is supposed to live in.
- The offline evaluation and the API run the same code.
- Any stage can be replaced by a name in the YAML file.
- One full training run fits on 2 CPUs and under 1 GB of memory.
- Tests and CI run offline on synthetic data.

## Non-goals

- State-of-the-art accuracy. There is no sequence model and no search over settings beyond a few by hand.
- Learning from clicks as they arrive. A model is a snapshot.
- Claims about real user behaviour. Offline metrics only count ratings that people gave anyway.

## Architecture

```mermaid
flowchart TB
  subgraph offline["Training (recommender.train)"]
    SRC[(ratings)] --> SPLIT[time split]
    SPLIT --> WIN[label windows]
    WIN --> FITW[fit retrievers<br/>before each window]
    FITW --> ROWS[candidates + features + labels]
    ROWS --> LTR[train LambdaRank]
    SPLIT --> FIT[fit retrievers<br/>on all history]
  end
  FIT --> BUNDLE[(models/vNNNN)]
  LTR --> BUNDLE
  BUNDLE --> LOAD
  subgraph online["Serving (Recommender.recommend)"]
    LOAD[load and check hashes] --> Q{user has<br/>a like?}
    Q -->|yes| POOL[four retrievers<br/>200 each, merged]
    POOL --> FEAT[features] --> RANK[ranker] --> RER[re-ranker] --> OUT[top k]
    Q -->|no| NEW[recent popularity<br/>in named genres] --> OUT
  end
```

## Stages

| Stage | Interface | Implementations |
|---|---|---|
| Source | `load() -> Dataset` | `movielens`, `synthetic` |
| Retriever | `fit(history)`, `retrieve(users, k)`, `score(users, items)`, `state()`, `restore(...)` | `popularity`, `item_cf`, `als`, `two_tower` |
| Index | `build(vectors)`, `search(queries, k)` | `exact`, `hnsw` |
| Ranker | `fit(features, labels, groups)`, `score(features)`, `dumps()`, `loads(text)` | `lambdarank`, `retrieval_order` |
| Re-ranker | `rerank(items, scores, k, catalogue)` | `none`, `mmr`, `genre_cap` |

The interfaces are in `src/recsys/core/stages.py`. An implementation registers itself with `@register("retriever", "als")`, and its module is listed in `core/registry.py`. Users and items are row numbers between stages. Raw ids appear only in the data source, the model folder and the API.

| Module | What it hides |
|---|---|
| `core/types.py` | `History`: the only thing a stage may learn from, closed at its `as_of` time |
| `data/split.py` | Turning shares of the timeline into histories, label windows and targets |
| `retrieval/embedding.py` | Index search, seen-item filtering and saving, shared by both embedding models |
| `retrieval/pool.py` | Merging sources and remembering who proposed what |
| `ranking/features.py` | Every feature definition |
| `recommender.py` | The path from user to list, and the training loop |
| `newcomers.py` | Lists for users without likes |
| `bundle.py` | Version folders, hashes and the pointer to the current one |

## Data flow of one request

1. The API turns the user id into a row number. An unknown id, or a user without likes, goes to the newcomer list.
2. Each of the four retrievers proposes 200 unseen movies.
3. The lists are merged by reciprocal rank. The pool remembers each source's score and rank.
4. `FeatureBuilder` adds user, item and user-item features from tables computed when the model was loaded.
5. LightGBM scores the pool.
6. The re-ranker walks down the ranked list and skips a movie when one of its genres already appears four times.

## What must stay true

| Rule | How it is kept | Test |
|---|---|---|
| No stage sees the future | Stages receive a `History`, which rejects events at or after `as_of` | `test_history_refuses_events_from_its_own_future`, `test_later_events_do_not_change_features` |
| Ranker labels are newer than the retrievers' data | Retrievers are refitted per label window | `test_no_snapshot_knows_its_own_future` |
| Misses of retrieval count | Metrics divide by all of a user's targets | `test_a_short_list_is_not_rewarded` |
| Users the ranker cannot help are still scored | Only training leaves them out | `test_every_system_is_scored_on_the_same_warm_users` |
| Evaluation and API give the same list | Both call `Recommender` | `test_one_user_gets_the_same_list_alone_and_in_a_batch`, `test_the_api_returns_what_the_recommender_chose` |
| A saved model answers like the trained one | State is saved as arrays and restored | `test_a_loaded_model_recommends_exactly_what_the_trained_one_did` |
| The hand-written gradients are right | Compared with finite differences | `test_gradients_match_finite_differences` |

## Decisions

| Decision | Record |
|---|---|
| A rating of 4 or 5 is a like | [0001](adr/0001-ratings-of-four-are-likes.md) |
| One cut in time, rolling label windows | [0002](adr/0002-split-by-time-with-rolling-label-windows.md) |
| Two-tower model in numpy | [0003](adr/0003-two-tower-in-numpy.md) |
| Exact search by default, HNSW measured | [0004](adr/0004-exact-search-by-default.md) |
| Four retrievers, one pool | [0005](adr/0005-merge-four-retrievers.md) |
| No demographics | [0006](adr/0006-leave-out-demographics.md) |
| Features in memory instead of Redis | [0007](adr/0007-features-in-process.md) |
| Model folders without pickles | [0008](adr/0008-model-folders-without-pickles.md) |
| A genre cap as the re-ranker | [0009](adr/0009-cap-genres-instead-of-mmr.md) |
| New items tested by hiding likes | [0010](adr/0010-hide-likes-to-test-new-items.md) |

## Failure modes

| What fails | What happens |
|---|---|
| GroupLens is unreachable | `recsys data` says so and points to `--from PATH` |
| Damaged or different zip | Refused before it reaches `data/raw/`, and checked again on every load |
| Crash while saving a model | The draft folder is never renamed, `CURRENT` still names the old version |
| Changed or damaged model file | Loading fails with the file's name |
| Bad model released | `recsys activate vNNNN`, then restart the server |
| Unknown user, or a user without likes | Popular movies, marked `popular` or `popular_in_genres` in the response |
| Unknown genre, bad id or `k` | HTTP 422 with the reason |
| New movie without likes | Retrievable only through its genre and decade vector, which rarely reaches the top 100. See the results |
| Tastes shift after training | Nothing notices. There is no monitoring and no scheduled training |

## Testing

- **Worked examples** for metrics, co-occurrence and re-ranking, with expected values calculated by hand.
- **Properties** for every retriever: unseen, unique, ordered candidates, the same after saving.
- **The whole pipeline** on synthetic data, where users have known favourite genres and the pipeline must beat a random order.
- **A real server process** in the benchmark test.
- **CI** runs lint, tests and `make smoke` without downloading anything.

## What would change at scale

| Now | Later | When |
|---|---|---|
| Exact search | HNSW, already behind the same interface | Around the size where the benchmark shows it ahead |
| History in memory in every process | A feature store such as Redis | Several API processes, or features that change between trainings |
| Two-tower in numpy on one core | PyTorch with sampled negatives on a GPU | More than a few million likes, or a sequence model |
| Popularity and seen lists as dense arrays per user batch | Precomputed lists and Bloom filters | Catalogues beyond about 100,000 items |
| Training by hand | Scheduled training with a gate against the current model | Real traffic. [production-ml-pipeline](https://github.com/MAJIIDMN/production-ml-pipeline) shows that loop |
| Offline metrics | An A/B test, because offline metrics favour what people already found | Real users |
