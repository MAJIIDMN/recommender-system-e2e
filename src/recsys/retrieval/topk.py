"""Best k per row, best first. Ties go to the lower item number so results are repeatable."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from recsys.core.types import NO_ITEM, Candidates


def top_k(scores: np.ndarray, k: int) -> Candidates:
    """Rows with fewer than k finite scores are padded."""
    k = min(k, scores.shape[1])
    if k < scores.shape[1]:
        items = np.sort(np.argpartition(-scores, k - 1, axis=1)[:, :k], axis=1)
    else:
        items = np.broadcast_to(np.arange(k), (len(scores), k))
    best = np.take_along_axis(scores, items, axis=1)
    order = np.argsort(-best, axis=1, kind="stable")
    items = np.take_along_axis(items, order, axis=1).astype(np.int32)
    best = np.take_along_axis(best, order, axis=1)
    return Candidates(np.where(np.isfinite(best), items, NO_ITEM), best)


def drop_seen(found: Candidates, seen: sparse.csr_matrix, k: int) -> Candidates:
    """Remove each row's seen items and keep the first k of the rest."""
    items = np.full((len(found.items), k), NO_ITEM, dtype=np.int32)
    scores = np.full((len(found.items), k), -np.inf, dtype=np.float32)
    for r, row in enumerate(found.items):
        known = seen.indices[seen.indptr[r] : seen.indptr[r + 1]]
        keep = np.flatnonzero((row != NO_ITEM) & ~np.isin(row, known))[:k]
        items[r, : len(keep)] = row[keep]
        scores[r, : len(keep)] = found.scores[r, keep]
    return Candidates(items, scores)
