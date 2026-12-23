"""Shared half of the embedding retrievers: search with an index, score with a dot product."""

from __future__ import annotations

from typing import Any

import numpy as np

from recsys.core.registry import StageSpec, create
from recsys.core.stages import State
from recsys.core.types import Candidates, History
from recsys.retrieval.topk import drop_seen


class EmbeddingRetriever:
    """A subclass implements `vectors` and gets retrieval, scoring and saving."""

    def __init__(self, index: dict[str, Any] | None = None) -> None:
        self._index = create("index", StageSpec.model_validate(index or {"impl": "exact"}))

    def vectors(self, history: History) -> tuple[np.ndarray, np.ndarray]:
        """Learn (user vectors, item vectors) from the history."""
        raise NotImplementedError

    def fit(self, history: History) -> None:
        users, items = self.vectors(history)
        self.restore({"users": users, "items": items}, history)

    def restore(self, state: State, history: History) -> None:
        self.user_vectors, self.item_vectors = state["users"], state["items"]
        self._seen = history.seen
        self._index.build(self.item_vectors)

    def state(self) -> State:
        return {"users": self.user_vectors, "items": self.item_vectors}

    def retrieve(self, users: np.ndarray, k: int) -> Candidates:
        seen = self._seen[users]
        # Ask for enough that k remain after the seen items are dropped.
        wanted = k + int(np.diff(seen.indptr).max(initial=0))
        return drop_seen(self._index.search(self.user_vectors[users], wanted), seen, k)

    def score(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.einsum("ud,ukd->uk", self.user_vectors[users], self.item_vectors[items])
