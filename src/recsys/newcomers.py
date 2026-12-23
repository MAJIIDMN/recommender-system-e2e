"""Lists for users without likes: what is popular now, narrowed to genres they name."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from recsys.core.types import NO_ITEM, History
from recsys.ranking.features import RECENT_DAYS
from recsys.retrieval.popularity import Popularity
from recsys.retrieval.topk import top_k


class UnknownGenre(ValueError):
    """A genre name that is not in the catalogue."""


class Newcomers:
    def __init__(self, history: History) -> None:
        self._catalogue = history.catalogue
        popularity = Popularity(days=RECENT_DAYS)
        popularity.fit(history)
        self._likes = popularity.state()["counts"]
        self._column = {name.lower(): n for n, name in enumerate(self._catalogue.genre_names)}

    def recommend(
        self, k: int, genres: Iterable[str] = (), seen: np.ndarray | None = None
    ) -> np.ndarray:
        """Popular items, best first. With genres, only items that have at least one of them."""
        scores = self._likes.copy()
        if columns := [self._find(name) for name in genres]:
            matching = self._catalogue.genres[:, columns].sum(axis=1)
            # An item that fits several of the named genres counts more than a partial fit.
            scores = np.where(matching > 0, scores * matching, -np.inf)
        if seen is not None:
            scores[seen] = -np.inf
        items = top_k(scores[None, :], k).items[0]
        return items[items != NO_ITEM]

    def _find(self, name: str) -> int:
        try:
            return self._column[name.strip().lower()]
        except KeyError:
            known = ", ".join(self._catalogue.genre_names)
            raise UnknownGenre(f"unknown genre {name!r}; choose from {known}") from None
