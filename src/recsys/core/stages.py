"""One interface per swappable stage. Implementations register under a name used in the YAML."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from recsys.core.types import Candidates, Catalogue, Dataset, History

State = dict[str, np.ndarray]


class Source(Protocol):
    def load(self) -> Dataset: ...


class Retriever(Protocol):
    """Picks a few hundred items per user out of the catalogue."""

    def fit(self, history: History) -> None: ...

    def retrieve(self, users: np.ndarray, k: int) -> Candidates:
        """Top k per user, without items the user has already rated."""
        ...

    def score(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Score of items[r, c] for users[r]. Same scale as `retrieve`."""
        ...

    def state(self) -> State:
        """Arrays that `restore` needs to serve without refitting."""
        ...

    def restore(self, state: State, history: History) -> None: ...


class Index(Protocol):
    """Maximum inner product search over item vectors."""

    def build(self, vectors: np.ndarray) -> None: ...

    def search(self, queries: np.ndarray, k: int) -> Candidates: ...


class Ranker(Protocol):
    """Orders the candidates of one user. `groups` holds the number of rows per user."""

    def fit(self, features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> None: ...

    def score(self, features: np.ndarray) -> np.ndarray: ...

    def dumps(self) -> str: ...

    def loads(self, text: str) -> None: ...


class Reranker(Protocol):
    """Chooses the final k from a ranked list, trading some score for variety."""

    def rerank(
        self, items: np.ndarray, scores: np.ndarray, k: int, catalogue: Catalogue
    ) -> np.ndarray:
        """Items in display order. `items` arrives best first."""
        ...
