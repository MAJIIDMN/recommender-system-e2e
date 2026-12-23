"""The online path: pool, rank, re-rank. Evaluation and the API both go through it."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from threadpoolctl import threadpool_limits

from recsys.config import Settings
from recsys.core.registry import SettingsError, create
from recsys.core.stages import Ranker, Reranker
from recsys.core.types import NO_ITEM, Candidates, Dataset, History
from recsys.data.split import Snapshot, Snapshots, make_snapshots
from recsys.newcomers import Newcomers
from recsys.ranking.features import FeatureBuilder
from recsys.retrieval.pool import CandidatePool, Pool

BATCH = 256


@dataclass(frozen=True)
class Recommendation:
    items: np.ndarray
    strategy: Literal["personal", "popular", "popular_in_genres"]


class Recommender:
    """Fitted stages as of one moment. A user with a like gets the personal path."""

    def __init__(
        self, history: History, pool: CandidatePool, ranker: Ranker, reranker: Reranker
    ) -> None:
        self.history, self.pool, self.ranker, self.reranker = history, pool, ranker, reranker
        self.features = FeatureBuilder(history)
        self.newcomers = Newcomers(history)

    def rank(self, users: np.ndarray) -> Candidates:
        """Every pooled candidate of each user in ranker order, before re-ranking."""
        batches = [self._rank(users[i : i + BATCH]) for i in range(0, len(users), BATCH)]
        width = max((b.items.shape[1] for b in batches), default=0)
        items = np.full((len(users), width), NO_ITEM, dtype=np.int32)
        scores = np.full((len(users), width), -np.inf)
        for n, batch in enumerate(batches):
            rows = slice(n * BATCH, n * BATCH + len(batch.items))
            items[rows, : batch.items.shape[1]] = batch.items
            scores[rows, : batch.items.shape[1]] = batch.scores
        return Candidates(items, scores)

    def _rank(self, users: np.ndarray) -> Candidates:
        pool: Pool = self.pool.retrieve(users)
        real = pool.items != NO_ITEM
        scores = np.full(pool.items.shape, -np.inf)
        scores[real] = self.ranker.score(self.features.build(users, pool)[0])
        order = np.argsort(-scores, axis=1, kind="stable")
        return Candidates(
            np.take_along_axis(pool.items, order, axis=1), np.take_along_axis(scores, order, axis=1)
        )

    def rerank(self, ranked: Candidates, k: int, reranker: Reranker | None = None) -> np.ndarray:
        """Final lists, users x k, padded."""
        reranker = reranker or self.reranker
        final = np.full((len(ranked.items), k), NO_ITEM, dtype=np.int32)
        for row, (items, scores) in enumerate(zip(ranked.items, ranked.scores, strict=True)):
            real = items != NO_ITEM
            chosen = reranker.rerank(items[real], scores[real], k, self.history.catalogue)
            final[row, : len(chosen)] = chosen
        return final

    def recommend(self, user: int | None, k: int, genres: Iterable[str] = ()) -> Recommendation:
        """`user` is a row number, or None for somebody unknown. `genres` only guides newcomers."""
        if user is not None and self.history.warm[user]:
            items = self.rerank(self.rank(np.array([user])), k)[0]
            return Recommendation(items[items != NO_ITEM], "personal")
        genres = list(genres)
        seen = None if user is None else self.history.seen[user].indices
        items = self.newcomers.recommend(k, genres, seen)
        return Recommendation(items, "popular_in_genres" if genres else "popular")


def new_pool(settings: Settings) -> CandidatePool:
    retrieval = settings.retrieval
    return CandidatePool(
        retrieval.sources, retrieval.per_source, seed=settings.seed, threads=settings.threads
    )


def new_ranker(settings: Settings) -> Ranker:
    return create("ranker", settings.ranker, seed=settings.seed, threads=settings.threads)


def training_rows(pool: CandidatePool, window: Snapshot) -> tuple[np.ndarray, ...]:
    """Features, labels and group sizes. Candidates are taken as retrieved.

    A user whose likes were all missed by retrieval has nothing to order and is left out here, but
    not from the evaluation.
    """
    targets = window.targets()
    users = np.array([u for u in targets if window.history.warm[u]], dtype=int)
    if not len(users):
        raise SettingsError("a label window has no user with a past; make split.window longer")
    found = pool.retrieve(users)
    features, groups = FeatureBuilder(window.history).build(users, found)
    items = np.split(found.items[found.items != NO_ITEM], np.cumsum(groups)[:-1])
    labels = [np.isin(i, targets[u]) for u, i in zip(users, items, strict=True)]
    useful = np.array([hit.any() for hit in labels], dtype=bool)
    flat = np.concatenate(labels)
    return features[np.repeat(useful, groups)], flat[np.repeat(useful, groups)], groups[useful]


Moment = Literal["val", "test", "now"]


def train(settings: Settings, dataset: Dataset, moment: Moment = "test") -> Recommender:
    """Fit everything as of the start of `val` or `test`, or on all events with `now`.

    The ranker learns from label windows that end before that moment. For each window the
    retrievers are fitted on what came before it, so the ranker sees candidates like those it will
    meet when serving.
    """
    snapshots = make_snapshots(dataset, settings.split, settings.positive_rating)
    history, windows = _windows(snapshots, moment)

    pool = new_pool(settings)

    def window_rows(window: Snapshot) -> tuple[np.ndarray, ...]:
        # A fresh History drops its cached matrices when this window is done.
        window = replace(window, history=replace(window.history))
        window_pool = new_pool(settings)
        window_pool.fit(window.history)
        return training_rows(window_pool, window)

    # One fit per thread and one BLAS thread per fit is faster than the other way round.
    with threadpool_limits(1, "blas"), ThreadPoolExecutor(settings.threads) as threads:
        final = threads.submit(pool.fit, history)
        rows = list(threads.map(window_rows, windows))
        final.result()
    ranker = new_ranker(settings)
    table = [np.concatenate(column) for column in zip(*rows, strict=True)]
    del rows
    ranker.fit(*table)
    return Recommender(history, pool, ranker, create("reranker", settings.reranker))


def _windows(snapshots: Snapshots, moment: Moment) -> tuple[History, list[Snapshot]]:
    if moment == "val":
        return snapshots.val.history, snapshots.ranker
    if moment == "test":
        return snapshots.test.history, [*snapshots.ranker, snapshots.val]
    return snapshots.now, [*snapshots.ranker, snapshots.val, snapshots.test]
