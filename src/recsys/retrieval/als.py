"""Matrix factorization for implicit feedback (Hu, Koren and Volinsky, 2008) via `implicit`."""

from __future__ import annotations

from typing import Any

import numpy as np

from recsys.core.registry import register
from recsys.core.types import History
from recsys.retrieval.content import content_features
from recsys.retrieval.embedding import EmbeddingRetriever


@register("retriever", "als")
class ALS(EmbeddingRetriever):
    """`content_ridge` controls how item vectors are guessed for items without any like."""

    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.05,
        alpha: float = 10,
        iterations: int = 15,
        content_ridge: float = 10,
        seed: int = 0,
        threads: int = 2,
        index: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(index)
        self.factors, self.regularization, self.alpha = factors, regularization, alpha
        self.iterations, self.content_ridge = iterations, content_ridge
        self.seed, self.threads = seed, threads

    def vectors(self, history: History) -> tuple[np.ndarray, np.ndarray]:
        from implicit.cpu.als import AlternatingLeastSquares
        from threadpoolctl import threadpool_limits

        # implicit runs its own threads; BLAS threads on top of them slow it down.
        with threadpool_limits(1, "blas"):
            model = AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.regularization,
                alpha=self.alpha,
                iterations=self.iterations,
                random_state=self.seed,
                num_threads=self.threads,
            )
            model.fit(history.liked, show_progress=False)
        items = model.item_factors.copy()
        rated = np.asarray(history.liked.sum(axis=0)).ravel() > 0
        items[~rated] = self._from_content(history, items, rated)[~rated]
        return model.user_factors.copy(), items

    def _from_content(self, history: History, items: np.ndarray, rated: np.ndarray) -> np.ndarray:
        """Ridge regression from genres and decade to the learned vectors."""
        x = content_features(history.catalogue)
        gram = x[rated].T @ x[rated] + self.content_ridge * np.eye(x.shape[1])
        return x @ np.linalg.solve(gram, x[rated].T @ items[rated]).astype(np.float32)
