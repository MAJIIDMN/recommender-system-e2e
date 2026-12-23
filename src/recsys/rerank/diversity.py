"""Re-rankers that look at genres."""

from __future__ import annotations

import numpy as np

from recsys.core.registry import register
from recsys.core.types import Catalogue


@register("reranker", "none")
class KeepOrder:
    def rerank(
        self, items: np.ndarray, scores: np.ndarray, k: int, catalogue: Catalogue
    ) -> np.ndarray:
        return items[:k]


@register("reranker", "mmr")
class MMR:
    """Maximal marginal relevance (Carbonell and Goldstein, 1998).

    Each step takes the item with the best mix of score and distance to the items already chosen.
    `relevance` 1 keeps the ranker's order, 0 looks only at genres. `window` limits how deep an
    item can be pulled from.
    """

    def __init__(self, relevance: float = 0.8, window: int = 50) -> None:
        if not 0 <= relevance <= 1:
            raise ValueError("mmr: relevance must be between 0 and 1")
        self.relevance, self.window = relevance, window

    def rerank(
        self, items: np.ndarray, scores: np.ndarray, k: int, catalogue: Catalogue
    ) -> np.ndarray:
        window = max(self.window, k)
        items, scores = items[:window], scores[:window].astype(np.float64)
        spread = np.ptp(scores) if len(scores) else 0
        gain = self.relevance * (scores - scores.min(initial=np.inf)) / (spread or 1)
        genres = catalogue.genre_unit[items]
        closest = np.zeros(len(items))
        chosen: list[int] = []
        for _ in range(min(k, len(items))):
            value = gain - (1 - self.relevance) * closest
            value[chosen] = -np.inf
            chosen.append(int(value.argmax()))
            closest = np.maximum(closest, genres @ genres[chosen[-1]])
        return items[chosen]


@register("reranker", "genre_cap")
class GenreCap:
    """At most `limit` items of any one genre, unless the list cannot be filled otherwise."""

    def __init__(self, limit: int = 4, window: int = 50) -> None:
        if limit < 1:
            raise ValueError("genre_cap: limit must be at least 1")
        self.limit, self.window = limit, window

    def rerank(
        self, items: np.ndarray, scores: np.ndarray, k: int, catalogue: Catalogue
    ) -> np.ndarray:
        items = items[: max(self.window, k)]
        used = np.zeros(len(catalogue.genre_names), dtype=int)
        kept, skipped = [], []
        for item in items:
            genres = catalogue.genres[item]
            if len(kept) < k and np.all(used[genres] < self.limit):
                used += genres
                kept.append(item)
            else:
                skipped.append(item)
        return np.array((kept + skipped)[:k], dtype=items.dtype)
