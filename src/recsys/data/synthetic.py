"""Made-up interactions for tests and the offline smoke run. No MovieLens rows are involved."""

from __future__ import annotations

import numpy as np

from recsys.core.registry import register
from recsys.core.types import Catalogue, Dataset, Interactions

GENRES = ["Action", "Comedy", "Drama", "Horror", "Romance", "Sci-Fi"]
DAY = 86_400
START = 1_600_000_000


@register("source", "synthetic")
class Synthetic:
    """Users like two genres, items follow a power law, and both keep arriving over time."""

    def __init__(
        self, users: int = 300, items: int = 200, per_user: int = 40, days: int = 200, seed: int = 0
    ) -> None:
        self.users, self.items, self.per_user, self.days = users, items, per_user, days
        self.seed = seed

    def load(self) -> Dataset:
        rng = np.random.default_rng(self.seed)
        n_genres = len(GENRES)
        genres = np.zeros((self.items, n_genres), dtype=bool)
        genres[np.arange(self.items), rng.integers(n_genres, size=self.items)] = True
        extra = rng.random(self.items) < 0.4
        genres[extra, rng.integers(n_genres, size=extra.sum())] = True
        # One item in ten is released in the second half, one user in five signs up late.
        released = np.where(
            rng.random(self.items) < 0.1, rng.uniform(self.days / 2, self.days, self.items), 0.0
        )
        joined = np.where(rng.random(self.users) < 0.2, rng.uniform(0, self.days, self.users), 0.0)
        popularity = 1 / np.arange(1, self.items + 1) ** 0.8
        rng.shuffle(popularity)

        columns: list[tuple[np.ndarray, ...]] = []
        for user in range(self.users):
            taste = np.zeros(n_genres)
            taste[rng.choice(n_genres, 2, replace=False)] = 1.0
            match = (genres @ taste) / genres.sum(axis=1)
            times = np.sort(rng.uniform(joined[user], self.days, self.per_user))
            weight = popularity * (0.2 + match)
            taken: list[int] = []
            for time in times:
                open_items = weight * (released <= time)
                open_items[taken] = 0
                taken.append(int(rng.choice(self.items, p=open_items / open_items.sum())))
            rating = np.clip(
                np.round(2.6 + 1.8 * match[taken] + rng.normal(0, 0.7, len(taken))), 1, 5
            )
            columns.append((np.full(len(taken), user), np.array(taken), rating, times))

        user, item, rating, time = (np.concatenate(c) for c in zip(*columns, strict=True))
        order = np.argsort(time, kind="stable")
        return Dataset(
            user_ids=np.arange(1, self.users + 1),
            catalogue=Catalogue(
                ids=np.arange(1, self.items + 1),
                titles=[f"Item {n}" for n in range(1, self.items + 1)],
                years=rng.integers(1960, 2021, self.items),
                genres=genres,
                genre_names=GENRES,
            ),
            interactions=Interactions(
                user[order].astype(np.int32),
                item[order].astype(np.int32),
                rating[order].astype(np.float32),
                (START + time[order] * DAY).astype(np.int64),
            ),
        )
