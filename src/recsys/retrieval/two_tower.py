"""Two-tower retrieval in numpy, with gradients written by hand.

Each tower maps sparse features to a unit vector. The user side sees an id and the likes that came
before the one being predicted. The item side sees an id, genres and decade, plus a learned bias
that carries popularity. Training is a softmax over the items of the batch.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from scipy import sparse

from recsys.core.registry import register
from recsys.core.types import History, Interactions
from recsys.retrieval.content import content_features
from recsys.retrieval.embedding import EmbeddingRetriever

Params = dict[str, np.ndarray]


class Tower:
    """Embedding sum, one residual ReLU layer, then scaling to length 1."""

    def __init__(
        self, features: int, dim: int, hidden: int, rng: np.random.Generator, dtype
    ) -> None:
        self.params: Params = {
            "embed": rng.normal(0, 0.1, (features, dim)).astype(dtype),
            "inner": rng.normal(0, np.sqrt(2 / dim), (dim, hidden)).astype(dtype),
            "shift": np.zeros(hidden, dtype),
            # Zero at the start, so training begins from the plain embedding sum.
            "outer": np.zeros((hidden, dim), dtype),
        }

    def forward(self, x: sparse.csr_matrix) -> tuple[np.ndarray, tuple]:
        p = self.params
        summed = x @ p["embed"]
        active = np.maximum(summed @ p["inner"] + p["shift"], 0)
        raw = summed + active @ p["outer"]
        length = np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
        return raw / length, (x, active, raw / length, length)

    def backward(self, grad: np.ndarray, cache: tuple) -> Params:
        x, active, unit, length = cache
        p = self.params
        raw = (grad - unit * (grad * unit).sum(axis=1, keepdims=True)) / length
        inner = (raw @ p["outer"].T) * (active > 0)
        summed = raw + inner @ p["inner"].T
        return {
            "embed": x.T @ summed,
            "inner": (x @ p["embed"]).T @ inner,
            "shift": inner.sum(axis=0),
            "outer": active.T @ raw,
        }


class TwoTowerModel:
    def __init__(
        self,
        user_features: int,
        item_features: int,
        dim: int,
        hidden: int,
        temperature: float,
        seed: int = 0,
        dtype: type = np.float32,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.temperature = temperature
        self.user = Tower(user_features, dim, hidden, rng, dtype)
        self.item = Tower(item_features, dim, hidden, rng, dtype)
        self.item.params["bias"] = np.zeros(item_features, dtype)

    @property
    def params(self) -> Params:
        """Every trainable array by name. Updating one in place updates the model."""
        towers = {"user": self.user, "item": self.item}
        return {f"{t}.{name}": p for t, tower in towers.items() for name, p in tower.params.items()}

    def loss_and_gradients(
        self,
        x_user: sparse.csr_matrix,
        x_item: sparse.csr_matrix,
        items: np.ndarray,
        log_share: np.ndarray,
    ) -> tuple[float, Params]:
        """Row r of both inputs is one like. The other rows' items are its negatives.

        `log_share` is the log probability of drawing each row's item. Popular items turn up as
        negatives more often, and subtracting it removes that bias (Yi et al., 2019).
        """
        users, user_cache = self.user.forward(x_user)
        vectors, item_cache = self.item.forward(x_item)
        # In place from here on: fresh batch x batch arrays would dominate the training time.
        logits = users @ vectors.T
        logits /= self.temperature
        logits += x_item @ self.item.params["bias"] - log_share
        same_item = items[:, None] == items
        np.fill_diagonal(same_item, False)
        logits[same_item] = -np.inf  # the liked item is not its own negative

        logits -= logits.max(axis=1, keepdims=True)
        share = np.exp(logits, out=logits)
        share /= share.sum(axis=1, keepdims=True)
        rows = np.arange(len(items))
        loss = -np.log(np.maximum(share[rows, rows], 1e-30)).mean()

        grad = share
        grad[rows, rows] -= 1
        grad /= len(items)
        user_grads = self.user.backward(grad @ vectors / self.temperature, user_cache)
        item_grads = self.item.backward(grad.T @ users / self.temperature, item_cache)
        item_grads["bias"] = x_item.T @ grad.sum(axis=0)
        return float(loss), {
            **{f"user.{name}": g for name, g in user_grads.items()},
            **{f"item.{name}": g for name, g in item_grads.items()},
        }

    def user_vectors(self, x: sparse.csr_matrix) -> np.ndarray:
        """Ready for inner product search: scaled by temperature, with a 1 to pick up the bias."""
        unit, _ = self.user.forward(x)
        return np.hstack([unit / self.temperature, np.ones((len(unit), 1))]).astype(np.float32)

    def item_vectors(self, x: sparse.csr_matrix) -> np.ndarray:
        unit, _ = self.item.forward(x)
        return np.hstack([unit, (x @ self.item.params["bias"])[:, None]]).astype(np.float32)


class Adam:
    def __init__(self, params: Params, rate: float, decay: float) -> None:
        self.params, self.rate, self.decay = params, rate, decay
        self._mean = {name: np.zeros_like(p) for name, p in params.items()}
        self._square = {name: np.zeros_like(p) for name, p in params.items()}
        self._steps = 0

    def step(self, grads: Params) -> None:
        self._steps += 1
        rate = self.rate * np.sqrt(1 - 0.999**self._steps) / (1 - 0.9**self._steps)
        for name, grad in grads.items():
            mean, square = self._mean[name], self._square[name]
            mean *= 0.9
            mean += 0.1 * grad
            square *= 0.999
            square += 0.001 * grad * grad
            param = self.params[name]
            param *= 1 - self.rate * self.decay
            param -= rate * mean / (np.sqrt(square) + 1e-8)


class _Features:
    """Builds the sparse tower inputs. A user's likes are kept in time order, one after another."""

    def __init__(self, history: History, max_likes: int) -> None:
        likes = history.positives
        order = np.argsort(likes.user, kind="stable")
        self.likes: Interactions = Interactions(
            likes.user[order], likes.item[order], likes.rating[order], np.zeros(len(order))
        )
        self.n_users, self.n_items = history.n_users, len(history.catalogue)
        self.max_likes = max_likes
        self.first = np.searchsorted(self.likes.user, np.arange(self.n_users + 1))
        self.content = content_features(history.catalogue)
        self.liked_by = np.bincount(self.likes.item, minlength=self.n_items)

    def users(self, users: np.ndarray, end: np.ndarray, keep_id: np.ndarray) -> sparse.csr_matrix:
        """Id plus the likes stored before position `end`, at most `max_likes` of them."""
        start = np.maximum(self.first[users], end - self.max_likes)
        counts = end - start
        rows = np.repeat(np.arange(len(users)), counts)
        offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        likes = self.likes.item[np.repeat(start, counts) + offsets]
        weights = np.repeat(1 / np.sqrt(np.maximum(counts, 1)), counts)
        ids = np.flatnonzero(keep_id)
        return sparse.csr_matrix(
            (
                np.concatenate([weights, np.ones(len(ids))]).astype(np.float32),
                (np.concatenate([rows, ids]), np.concatenate([self.n_users + likes, users[ids]])),
            ),
            shape=(len(users), self.n_users + self.n_items),
        )

    def items(self, items: np.ndarray, keep_id: np.ndarray) -> sparse.csr_matrix:
        ids = sparse.csr_matrix(
            (keep_id.astype(np.float32), (np.arange(len(items)), items)),
            shape=(len(items), self.n_items),
        )
        return sparse.hstack([ids, sparse.csr_matrix(self.content[items])], format="csr")


@register("retriever", "two_tower")
class TwoTower(EmbeddingRetriever):
    """`id_dropout` hides ids at random, so an item without likes can live on its content."""

    def __init__(
        self,
        dim: int = 32,
        hidden: int = 64,
        temperature: float = 1.0,
        epochs: int = 4,
        batch: int = 512,
        rate: float = 0.002,
        decay: float = 0.01,
        id_dropout: float = 0.5,
        max_likes: int = 100,
        seed: int = 0,
        index: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(index)
        self.dim, self.hidden, self.temperature = dim, hidden, temperature
        self.epochs, self.batch, self.rate, self.decay = epochs, batch, rate, decay
        self.id_dropout, self.max_likes, self.seed = id_dropout, max_likes, seed
        self.losses: list[float] = []

    def vectors(self, history: History) -> tuple[np.ndarray, np.ndarray]:
        features = _Features(history, self.max_likes)
        model = TwoTowerModel(
            features.n_users + features.n_items,
            features.n_items + features.content.shape[1],
            self.dim,
            self.hidden,
            self.temperature,
            self.seed,
        )
        adam = Adam(model.params, self.rate, self.decay)
        self.losses = []
        for _ in range(self.epochs):
            losses = [adam_step(model, adam, *batch) for batch in self._batches(features)]
            self.losses.append(float(np.mean(losses)))

        everyone, everything = np.arange(features.n_users), np.arange(features.n_items)
        x_user = features.users(everyone, features.first[1:], np.diff(features.first) > 0)
        return (
            model.user_vectors(x_user),
            model.item_vectors(features.items(everything, features.liked_by > 0)),
        )

    def _batches(self, features: _Features) -> Iterator[tuple]:
        # A new stream per epoch, still fixed by the seed.
        rng = np.random.default_rng([self.seed, len(self.losses)])
        likes = features.likes
        log_share = np.log(np.maximum(features.liked_by, 1) / max(len(likes), 1)).astype(np.float32)
        order = rng.permutation(len(likes))
        for start in range(0, len(order), self.batch):
            rows = order[start : start + self.batch]
            if len(rows) < 2:
                continue  # a single like has no negatives
            keep = rng.random((2, len(rows))) >= self.id_dropout
            items = likes.item[rows]
            yield (
                features.users(likes.user[rows], rows, keep[0]),
                features.items(items, keep[1]),
                items,
                log_share[items],
            )


def adam_step(model: TwoTowerModel, adam: Adam, *batch: Any) -> float:
    loss, grads = model.loss_and_gradients(*batch)
    adam.step(grads)
    return loss
