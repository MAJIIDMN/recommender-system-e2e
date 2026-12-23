"""Data that travels between stages. Users and items are row numbers, never raw ids."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse

NO_ITEM = -1


@dataclass(frozen=True)
class Catalogue:
    """Every item that can be recommended, whether or not anyone has rated it."""

    ids: np.ndarray
    titles: list[str]
    years: np.ndarray
    genres: np.ndarray  # bool, items x genres
    genre_names: list[str]

    def __len__(self) -> int:
        return len(self.ids)

    @cached_property
    def genre_unit(self) -> np.ndarray:
        """Genre rows scaled to length 1, so a dot product is a cosine."""
        rows = self.genres.astype(np.float32)
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


@dataclass(frozen=True)
class Interactions:
    """Ratings in time order."""

    user: np.ndarray
    item: np.ndarray
    rating: np.ndarray
    time: np.ndarray

    def __post_init__(self) -> None:
        if not len(self.user) == len(self.item) == len(self.rating) == len(self.time):
            raise ValueError("interaction columns differ in length")
        if np.any(np.diff(self.time) < 0):
            raise ValueError("interactions must be sorted by time")

    def __len__(self) -> int:
        return len(self.user)

    def take(self, rows: np.ndarray | slice) -> Interactions:
        return Interactions(self.user[rows], self.item[rows], self.rating[rows], self.time[rows])

    def between(self, start: float, end: float) -> Interactions:
        """Events with start <= time < end."""
        first, last = np.searchsorted(self.time, [start, end], side="left")
        return self.take(slice(first, last))


@dataclass(frozen=True)
class Dataset:
    user_ids: np.ndarray
    catalogue: Catalogue
    interactions: Interactions


@dataclass(frozen=True)
class History:
    """All a stage may learn from: events before `as_of`. Later events are not reachable from it."""

    events: Interactions
    catalogue: Catalogue
    n_users: int
    as_of: int
    positive_rating: float = 4

    def __post_init__(self) -> None:
        if len(self.events) and self.events.time[-1] >= self.as_of:
            raise ValueError("history contains events at or after its as_of time")

    @cached_property
    def positives(self) -> Interactions:
        return self.events.take(self.events.rating >= self.positive_rating)

    @cached_property
    def liked(self) -> sparse.csr_matrix:
        """Users x items, 1 where the user rated the item positively."""
        return self._matrix(self.positives)

    @cached_property
    def seen(self) -> sparse.csr_matrix:
        """Users x items, 1 where the user rated the item at all."""
        return self._matrix(self.events)

    @cached_property
    def warm(self) -> np.ndarray:
        """True for users with at least one positive, the ones a personal model can serve."""
        return np.diff(self.liked.indptr) > 0

    def _matrix(self, events: Interactions) -> sparse.csr_matrix:
        ones = np.ones(len(events), dtype=np.float32)
        shape = (self.n_users, len(self.catalogue))
        matrix = sparse.csr_matrix((ones, (events.user, events.item)), shape=shape)
        matrix.data[:] = 1  # a repeated rating still counts once
        matrix.sort_indices()
        return matrix


@dataclass(frozen=True)
class Candidates:
    """One row per user, best first, padded with NO_ITEM and -inf."""

    items: np.ndarray
    scores: np.ndarray
