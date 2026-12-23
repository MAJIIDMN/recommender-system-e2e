"""Several retrievers searched together, their candidates merged into one pool per user."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from recsys.core.registry import StageSpec, create
from recsys.core.stages import Retriever, State
from recsys.core.types import NO_ITEM, Candidates, History

RANK_OFFSET = 60  # Cormack et al. (2009), reciprocal rank fusion


@dataclass(frozen=True)
class Pool:
    """Users x candidates, padded with NO_ITEM, best fused score first.

    `scores` and `reciprocal_ranks` add a last axis with one entry per source. The reciprocal rank
    is 0 when that source did not propose the item.
    """

    items: np.ndarray
    fused: np.ndarray
    scores: np.ndarray
    reciprocal_ranks: np.ndarray


class CandidatePool:
    def __init__(self, sources: list[StageSpec], per_source: int, **defaults: Any) -> None:
        self.per_source = per_source
        # Numbered, because one implementation may appear twice with different settings.
        self.names = [f"{spec.impl}_{n}" for n, spec in enumerate(sources)]
        self.retrievers: list[Retriever] = [
            create("retriever", spec, **defaults) for spec in sources
        ]

    def fit(self, history: History) -> None:
        for retriever in self.retrievers:
            retriever.fit(history)

    def state(self) -> State:
        return {
            f"{name}.{key}": value
            for name, retriever in zip(self.names, self.retrievers, strict=True)
            for key, value in retriever.state().items()
        }

    def restore(self, state: State, history: History) -> None:
        for name, retriever in zip(self.names, self.retrievers, strict=True):
            own = {k.partition(".")[2]: v for k, v in state.items() if k.partition(".")[0] == name}
            retriever.restore(own, history)

    def retrieve(self, users: np.ndarray) -> Pool:
        found = [r.retrieve(users, self.per_source) for r in self.retrievers]
        merged = [_fuse([f.items[row] for f in found]) for row in range(len(users))]
        width = max((len(items) for items, _, _ in merged), default=0)
        items = np.full((len(users), width), NO_ITEM, dtype=np.int32)
        fused = np.full((len(users), width), -np.inf, dtype=np.float32)
        ranks = np.zeros((len(users), width, len(found)), dtype=np.float32)
        for row, (own, score, reciprocal) in enumerate(merged):
            items[row, : len(own)] = own
            fused[row, : len(own)] = score
            ranks[row, : len(own)] = reciprocal
        scores = np.stack([r.score(users, items) for r in self.retrievers], axis=2)
        return Pool(items, fused, scores, ranks)

    def top(self, users: np.ndarray, k: int) -> Candidates:
        """The first k of the pool, in fused order."""
        pool = self.retrieve(users)
        return Candidates(pool.items[:, :k], pool.fused[:, :k])


def _fuse(lists: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distinct items by fused score, with that score and each list's reciprocal rank."""
    items, column = np.unique(np.concatenate(lists), return_inverse=True)
    reciprocal = np.zeros((len(items), len(lists)), dtype=np.float32)
    start = 0
    for source, ranked in enumerate(lists):
        at = column[start : start + len(ranked)]
        reciprocal[at, source] = 1 / (RANK_OFFSET + 1 + np.arange(len(ranked)))
        start += len(ranked)
    fused = reciprocal.sum(axis=1)
    order = np.argsort(-fused, kind="stable")
    order = order[items[order] != NO_ITEM]
    return items[order], fused[order], reciprocal[order]
