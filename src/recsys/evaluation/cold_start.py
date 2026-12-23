"""How well users and items without a past are served."""

from __future__ import annotations

from typing import Any

import numpy as np

from recsys.core.types import History, Interactions
from recsys.data.split import Snapshot
from recsys.evaluation import metrics
from recsys.newcomers import Newcomers
from recsys.retrieval.embedding import EmbeddingRetriever
from recsys.retrieval.popularity import Popularity

FIRST_LIKES = 5


def new_users(window: Snapshot, k: int = 10) -> dict[str, Any]:
    """Users without a like before the window.

    Their first likes stand in for a sign-up form: the two most frequent genres among them are the
    genres "named". Every strategy is scored on the likes that follow, without the first ones.
    """
    history, likes = window.history, window.future
    likes = likes.take(likes.rating >= history.positive_rating)
    names = np.array(history.catalogue.genre_names)
    newcomers = Newcomers(history)
    all_time = Popularity()
    all_time.fit(history)
    counts = all_time.state()["counts"]

    lists: dict[str, list[np.ndarray]] = {"popular, all time": [], "popular, 30 days": []}
    lists["popular, 30 days, named genres"] = []
    targets = []
    for user in np.unique(likes.user):
        items = likes.item[likes.user == user]
        if history.warm[user] or len(items) <= FIRST_LIKES:
            continue
        first, rest = items[:FIRST_LIKES], items[FIRST_LIKES:]
        frequent = history.catalogue.genres[first].sum(axis=0)
        named = names[np.argsort(-frequent, kind="stable")[:2]]
        seen = np.concatenate([history.seen[user].indices, first])
        open_counts = counts.copy()
        open_counts[seen] = -1
        lists["popular, all time"].append(np.argsort(-open_counts, kind="stable")[:k])
        lists["popular, 30 days"].append(newcomers.recommend(k, seen=seen))
        lists["popular, 30 days, named genres"].append(newcomers.recommend(k, named, seen))
        targets.append(rest)
    if not targets:
        return {"users": 0, "strategies": {}}
    return {
        "users": len(targets),
        "strategies": {
            name: {
                "ndcg@10": float(metrics.ndcg(np.array(rows), targets, k).mean()),
                "hit_rate@10": float(metrics.hit_rate(np.array(rows), targets, k).mean()),
            }
            for name, rows in lists.items()
        },
    }


def hide_items(history: History, share: float, seed: int) -> tuple[History, np.ndarray]:
    """The same history without any event of a random share of the liked items."""
    liked = np.unique(history.positives.item)
    rng = np.random.default_rng(seed)
    hidden = np.sort(rng.choice(liked, max(1, int(share * len(liked))), replace=False))
    events: Interactions = history.events.take(~np.isin(history.events.item, hidden))
    return (
        History(events, history.catalogue, history.n_users, history.as_of, history.positive_rating),
        hidden,
    )


def new_items(
    window: Snapshot, history: History, models: dict[str, EmbeddingRetriever], new: np.ndarray
) -> dict[str, Any]:
    """Placement of items the models never saw a like for.

    `percentile` is the share of the other new items that rank below a liked one. Guessing gives
    0.5. `recall@100` asks for a place in the first 100 of the whole catalogue.
    """
    targets = {u: np.intersect1d(t, new) for u, t in window.targets().items() if history.warm[u]}
    targets = {u: t for u, t in targets.items() if len(t)}
    users = np.array(list(targets), dtype=int)
    result: dict[str, Any] = {
        "items": len(new),
        "users": len(users),
        "likes": int(sum(map(len, targets.values()))),
        "models": {},
    }
    if not len(users):
        return result

    genres = history.catalogue.genre_unit
    taste = history.liked[users] @ genres
    scores = {
        name: _score_all(model, users, len(history.catalogue)) for name, model in models.items()
    }
    scores["genre overlap only"] = taste @ genres.T
    seen = window.history.seen[users].nonzero()
    for name, table in scores.items():
        table = table.astype(np.float64)
        table[seen] = -np.inf
        percentiles, found = [], []
        for row, user in enumerate(users):
            for item in targets[user]:
                others = table[row, new[new != item]]
                below = (others < table[row, item]).mean() + (others == table[row, item]).mean() / 2
                percentiles.append(below)
                better = (table[row] > table[row, item]).sum()
                tied = (table[row] == table[row, item]).sum() - 1
                found.append(better + tied / 2 < 100)
        result["models"][name] = {
            "percentile": float(np.mean(percentiles)),
            "recall@100": float(np.mean(found)),
        }
    return result


def _score_all(model: EmbeddingRetriever, users: np.ndarray, n_items: int) -> np.ndarray:
    """Users x catalogue. A few users at a time, or gathering item vectors takes 600 MB."""
    batches = np.array_split(users, len(users) // 32 + 1)
    return np.vstack([model.score(b, np.tile(np.arange(n_items), (len(b), 1))) for b in batches])
