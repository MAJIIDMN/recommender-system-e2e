"""Most liked items, optionally only the recent past."""

from __future__ import annotations

import numpy as np

from recsys.core.registry import register
from recsys.core.stages import State
from recsys.core.types import Candidates, History
from recsys.retrieval.topk import top_k

DAY = 86_400


@register("retriever", "popularity")
class Popularity:
    def __init__(self, days: int | None = None) -> None:
        self.days = days

    def fit(self, history: History) -> None:
        likes = history.positives
        if self.days:
            likes = likes.between(history.as_of - self.days * DAY, history.as_of)
        counts = np.bincount(likes.item, minlength=len(history.catalogue))
        self.restore({"counts": counts.astype(np.float32)}, history)

    def restore(self, state: State, history: History) -> None:
        self._counts = state["counts"]
        self._seen = history.seen

    def state(self) -> State:
        return {"counts": self._counts}

    def retrieve(self, users: np.ndarray, k: int) -> Candidates:
        scores = np.tile(self._counts, (len(users), 1))
        scores[self._seen[users].nonzero()] = -np.inf
        return top_k(scores, k)

    def score(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return self._counts[items]
