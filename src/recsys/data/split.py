"""Global time split: a moment in time separates what is known from what is predicted."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recsys.config import Split
from recsys.core.types import Dataset, History, Interactions


@dataclass(frozen=True)
class Snapshot:
    """What was known at a moment, and what happened in the window after it."""

    history: History
    future: Interactions

    def targets(self) -> dict[int, np.ndarray]:
        """Items each user liked in the window. Users without any are left out."""
        liked = self.future.take(self.future.rating >= self.history.positive_rating)
        order = np.argsort(liked.user, kind="stable")
        users, starts = np.unique(liked.user[order], return_index=True)
        groups = np.split(liked.item[order], starts[1:])
        return {int(u): np.unique(items) for u, items in zip(users, groups, strict=True)}


@dataclass(frozen=True)
class Snapshots:
    ranker: list[Snapshot]
    val: Snapshot
    test: Snapshot
    now: History  # every event, for a model that goes live


def make_snapshots(dataset: Dataset, split: Split, positive_rating: float) -> Snapshots:
    events = dataset.interactions

    def moment(share: float) -> int:
        # Events that share a timestamp all fall on the later side.
        if share >= 1:
            return int(events.time[-1]) + 1
        return int(events.time[int(round(share * len(events)))])

    def history(as_of: int) -> History:
        return History(
            events=events.between(-np.inf, as_of),
            catalogue=dataset.catalogue,
            n_users=len(dataset.user_ids),
            as_of=as_of,
            positive_rating=positive_rating,
        )

    def snapshot(start: float, end: float) -> Snapshot:
        return Snapshot(history(moment(start)), events.between(moment(start), moment(end)))

    starts = [split.val_from - n * split.window for n in range(split.ranker_windows, 0, -1)]
    return Snapshots(
        ranker=[snapshot(start, start + split.window) for start in starts],
        val=snapshot(split.val_from, split.test_from),
        test=snapshot(split.test_from, 1),
        now=history(moment(1)),
    )
