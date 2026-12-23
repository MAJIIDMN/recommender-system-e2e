"""Second-stage models."""

from __future__ import annotations

import numpy as np

from recsys.core.registry import register


@register("ranker", "retrieval_order")
class RetrievalOrder:
    """No second stage: keeps the fused order of the pool, which is feature 0."""

    def fit(self, features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> None:
        pass

    def score(self, features: np.ndarray) -> np.ndarray:
        return features[:, 0]

    def dumps(self) -> str:
        return ""

    def loads(self, text: str) -> None:
        pass


@register("ranker", "lambdarank")
class LambdaRank:
    """LightGBM trees that optimise nDCG over each user's candidates."""

    def __init__(
        self,
        trees: int = 150,
        rate: float = 0.05,
        leaves: int = 15,
        min_leaf: int = 100,
        feature_share: float = 0.7,
        truncation: int = 20,
        seed: int = 0,
        threads: int = 2,
    ) -> None:
        self.trees = trees
        self.params = {
            "objective": "lambdarank",
            "learning_rate": rate,
            "num_leaves": leaves,
            "min_data_in_leaf": min_leaf,
            "feature_fraction": feature_share,
            "lambdarank_truncation_level": truncation,
            "seed": seed,
            "num_threads": threads,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }

    def fit(self, features: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> None:
        import lightgbm

        data = lightgbm.Dataset(features, label=labels, group=groups)
        self._model = lightgbm.train(self.params, data, num_boost_round=self.trees)

    def score(self, features: np.ndarray) -> np.ndarray:
        # One thread: starting more costs longer than scoring one user's candidates.
        return self._model.predict(features, num_threads=1)

    def dumps(self) -> str:
        return self._model.model_to_string()

    def loads(self, text: str) -> None:
        import lightgbm

        self._model = lightgbm.Booster(model_str=text)

    def importance(self) -> np.ndarray:
        """Total gain per feature, as a share."""
        gain = self._model.feature_importance("gain")
        return gain / gain.sum()
