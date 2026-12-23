"""Item-item co-occurrence: people who liked this also liked that."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from recsys.core.registry import register
from recsys.core.stages import State
from recsys.core.types import Candidates, History
from recsys.retrieval.topk import top_k

BLOCK = 512


@register("retriever", "item_cf")
class ItemCF:
    """Cosine of co-occurrence counts, damped for rare items, summed over the user's likes."""

    def __init__(self, neighbours: int = 100, shrink: float = 20) -> None:
        self.neighbours, self.shrink = neighbours, shrink

    def fit(self, history: History) -> None:
        liked = history.liked
        by_item = liked.T.tocsr()
        norm = np.sqrt(np.asarray(liked.sum(axis=0)).ravel())
        blocks = []
        # A block at a time: the full co-occurrence matrix is nearly dense.
        for start in range(0, liked.shape[1], BLOCK):
            together = (by_item[start : start + BLOCK] @ liked).toarray()
            rows = np.arange(len(together))
            together[rows, start + rows] = 0
            similarity = together / (np.outer(norm[start : start + BLOCK], norm) + self.shrink)
            near = top_k(similarity, self.neighbours)
            blocks.append(
                sparse.csr_matrix(
                    (
                        near.scores.ravel(),
                        (np.repeat(rows, near.items.shape[1]), near.items.ravel()),
                    ),
                    shape=similarity.shape,
                )
            )
        near = sparse.vstack(blocks, format="csr").astype(np.float32)
        near.eliminate_zeros()
        self.restore({"data": near.data, "indices": near.indices, "indptr": near.indptr}, history)

    def restore(self, state: State, history: History) -> None:
        n = len(history.catalogue)
        self._near = sparse.csr_matrix(
            (state["data"], state["indices"], state["indptr"]), shape=(n, n)
        )
        self._liked, self._seen = history.liked, history.seen

    def state(self) -> State:
        near = self._near
        return {"data": near.data, "indices": near.indices, "indptr": near.indptr}

    def _all_scores(self, users: np.ndarray) -> np.ndarray:
        return (self._liked[users] @ self._near).toarray()

    def retrieve(self, users: np.ndarray, k: int) -> Candidates:
        scores = self._all_scores(users)
        scores[scores == 0] = -np.inf  # no co-occurrence is no reason to recommend
        scores[self._seen[users].nonzero()] = -np.inf
        return top_k(scores, k)

    def score(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.take_along_axis(self._all_scores(users), items, axis=1)
