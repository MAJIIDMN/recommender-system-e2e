"""Inner product search: exact, and approximate with an HNSW graph."""

from __future__ import annotations

import numpy as np

from recsys.core.registry import register
from recsys.core.types import NO_ITEM, Candidates
from recsys.retrieval.topk import top_k


@register("index", "exact")
class ExactIndex:
    def build(self, vectors: np.ndarray) -> None:
        self._vectors = vectors

    def search(self, queries: np.ndarray, k: int) -> Candidates:
        return top_k(queries @ self._vectors.T, k)


@register("index", "hnsw")
class HnswIndex:
    """`ef_search` trades recall for speed. It is raised to k when k is larger."""

    def __init__(self, links: int = 32, ef_construction: int = 200, ef_search: int = 128) -> None:
        self.links, self.ef_construction, self.ef_search = links, ef_construction, ef_search

    def build(self, vectors: np.ndarray) -> None:
        import faiss

        self._index = faiss.IndexHNSWFlat(vectors.shape[1], self.links, faiss.METRIC_INNER_PRODUCT)
        self._index.hnsw.efConstruction = self.ef_construction
        # The graph depends on insertion order, so more than one thread makes it unrepeatable.
        threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
        try:
            self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        finally:
            faiss.omp_set_num_threads(threads)

    def search(self, queries: np.ndarray, k: int) -> Candidates:
        k = min(k, self._index.ntotal)
        self._index.hnsw.efSearch = max(self.ef_search, k)
        scores, items = self._index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
        return Candidates(items.astype(np.int32), np.where(items == NO_ITEM, -np.inf, scores))
