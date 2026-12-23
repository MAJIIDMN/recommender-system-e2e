"""Ranker inputs. Everything comes from one History, so training and serving agree."""

from __future__ import annotations

import numpy as np

from recsys.core.types import NO_ITEM, History
from recsys.retrieval.pool import Pool

DAY = 86_400
RECENT_DAYS = 30

USER = ["user_likes", "user_like_share", "user_mean_rating", "user_idle_days", "user_breadth"]
ITEM = [
    "item_like_share",
    "item_recent_share",
    "item_trend",
    "item_approval",
    "item_age_years",
    "item_known_days",
]
PAIR = ["genre_match", "year_gap"]


def feature_names(sources: list[str]) -> list[str]:
    """Column order of `FeatureBuilder.build`. The fused retrieval score comes first."""
    per_source = [f"{name}_{kind}" for name in sources for kind in ("score", "rank")]
    return ["fused", *per_source, *USER, *ITEM, *PAIR]


class FeatureBuilder:
    def __init__(self, history: History) -> None:
        self._catalogue = history.catalogue
        self._user = self._user_table(history)
        self._item = self._item_table(history)
        taste = np.asarray(history.liked @ history.catalogue.genre_unit)
        self._taste = taste / np.maximum(np.linalg.norm(taste, axis=1, keepdims=True), 1e-9)
        years = history.catalogue.years.astype(np.float32)
        self._liked_year = history.liked @ years / np.maximum(np.diff(history.liked.indptr), 1)

    @staticmethod
    def _user_table(history: History) -> np.ndarray:
        events, n = history.events, history.n_users
        count = np.bincount(events.user, minlength=n)
        likes = np.bincount(history.positives.user, minlength=n)
        ratings = np.bincount(events.user, weights=events.rating, minlength=n)
        last = np.full(n, history.as_of, dtype=np.int64)
        last[events.user] = events.time  # sorted by time, so the newest event wins
        genres_liked = np.asarray(history.liked @ history.catalogue.genres.astype(np.float32))
        share = genres_liked / np.maximum(genres_liked.sum(axis=1, keepdims=True), 1)
        some = np.maximum(count, 1)
        return np.stack(
            [
                np.log1p(likes),
                likes / some,
                ratings / some,
                (history.as_of - last) / DAY,
                1 - (share**2).sum(axis=1),
            ],
            axis=1,
        ).astype(np.float32)

    @staticmethod
    def _item_table(history: History) -> np.ndarray:
        events, likes, n = history.events, history.positives, len(history.catalogue)
        recent = likes.between(history.as_of - RECENT_DAYS * DAY, history.as_of)
        # Shares instead of counts: a later snapshot holds more events for every item.
        total = np.log((np.bincount(likes.item, minlength=n) + 1) / (len(likes) + n))
        lately = np.log((np.bincount(recent.item, minlength=n) + 1) / (len(recent) + n))
        rated = np.bincount(events.item, minlength=n)
        liked = np.bincount(likes.item, minlength=n)
        average = len(likes) / max(len(events), 1)
        first = np.full(n, history.as_of, dtype=np.int64)
        first[events.item[::-1]] = events.time[::-1]
        year = np.datetime64(history.as_of, "s").astype("datetime64[Y]").astype(int) + 1970
        return np.stack(
            [
                total,
                lately,
                lately - total,
                (liked + 10 * average) / (rated + 10),
                year - history.catalogue.years,
                (history.as_of - first) / DAY,
            ],
            axis=1,
        ).astype(np.float32)

    def build(self, users: np.ndarray, pool: Pool) -> tuple[np.ndarray, np.ndarray]:
        """One row per real candidate, user after user, and the number of rows per user."""
        real = pool.items != NO_ITEM
        groups = real.sum(axis=1)
        items = pool.items[real]
        rows = np.repeat(np.arange(len(users)), groups)
        users = users[rows]
        scores = pool.scores[real]
        columns = [pool.fused[real][:, None]]
        for source in range(scores.shape[1]):
            # Retrievers are refitted per snapshot, so only relative scores carry over.
            columns += [
                _standardise(scores[:, source], rows, groups)[:, None],
                pool.reciprocal_ranks[real][:, source, None],
            ]
        genres = self._catalogue.genre_unit[items]
        columns += [
            self._user[users],
            self._item[items],
            np.einsum("rg,rg->r", self._taste[users], genres)[:, None],
            np.abs(self._catalogue.years[items] - self._liked_year[users])[:, None],
        ]
        return np.hstack(columns).astype(np.float32), groups


def _standardise(values: np.ndarray, rows: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Mean 0 and deviation 1 within each user's candidates."""
    size = np.maximum(groups, 1)
    mean = np.bincount(rows, weights=values, minlength=len(groups)) / size
    centred = values - mean[rows]
    spread = np.sqrt(np.bincount(rows, weights=centred**2, minlength=len(groups)) / size)
    return centred / np.maximum(spread, 1e-9)[rows]
