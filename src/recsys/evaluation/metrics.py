"""Ranking metrics per user, and list qualities beyond accuracy.

`items` is users x k, best first, padded with NO_ITEM. `targets[r]` holds what user r went on to
like. Targets that never made the list count as misses, so nothing is assumed about retrieval.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from recsys.core.types import NO_ITEM, Catalogue


def hits(items: np.ndarray, targets: Sequence[np.ndarray]) -> np.ndarray:
    """True where a listed item is one of the user's targets."""
    return np.array([np.isin(row, t) for row, t in zip(items, targets, strict=True)]).reshape(
        items.shape
    )


def recall(items: np.ndarray, targets: Sequence[np.ndarray], k: int) -> np.ndarray:
    """Share of the user's targets found in the first k."""
    return hits(items[:, :k], targets).sum(axis=1) / _sizes(targets)


def ndcg(items: np.ndarray, targets: Sequence[np.ndarray], k: int) -> np.ndarray:
    hit = hits(items[:, :k], targets)
    discount = 1 / np.log2(np.arange(2, k + 2))
    best = np.concatenate([[0], np.cumsum(discount)])[np.minimum(_sizes(targets), k)]
    return hit @ discount[: hit.shape[1]] / best


def average_precision(items: np.ndarray, targets: Sequence[np.ndarray], k: int) -> np.ndarray:
    """AP@k, divided by min(k, number of targets)."""
    hit = hits(items[:, :k], targets)
    precision = np.cumsum(hit, axis=1) / np.arange(1, hit.shape[1] + 1)
    return (precision * hit).sum(axis=1) / np.minimum(_sizes(targets), k)


def hit_rate(items: np.ndarray, targets: Sequence[np.ndarray], k: int) -> np.ndarray:
    return hits(items[:, :k], targets).any(axis=1).astype(float)


def _sizes(targets: Sequence[np.ndarray]) -> np.ndarray:
    sizes = np.array([len(t) for t in targets])
    if np.any(sizes == 0):
        raise ValueError("every evaluated user needs at least one target")
    return sizes


def coverage(items: np.ndarray, catalogue: Catalogue) -> float:
    """Share of the catalogue that appears in at least one list."""
    return len(np.unique(items[items != NO_ITEM])) / len(catalogue)


def intra_list_diversity(items: np.ndarray, catalogue: Catalogue) -> np.ndarray:
    """Mean genre distance (1 - cosine) over all pairs in each list."""
    out = np.zeros(len(items))
    for r, row in enumerate(items):
        genres = catalogue.genre_unit[row[row != NO_ITEM]]
        n = len(genres)
        if n > 1:
            similarity = genres @ genres.T
            out[r] = 1 - (similarity.sum() - np.trace(similarity)) / (n * (n - 1))
    return out


def novelty(items: np.ndarray, liked_by: np.ndarray, n_users: int) -> np.ndarray:
    """Mean -log2 of the share of users who liked each listed item. Higher is less obvious."""
    # Add-one smoothing keeps an item nobody liked finite.
    surprise = -np.log2((liked_by + 1) / (n_users + 1))
    listed = items != NO_ITEM
    return np.where(listed, surprise[items], 0).sum(axis=1) / np.maximum(listed.sum(axis=1), 1)


def bootstrap_interval(
    values: np.ndarray, resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of the mean when users are drawn again with replacement."""
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(len(values), size=len(values))].mean() for _ in range(resamples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)
