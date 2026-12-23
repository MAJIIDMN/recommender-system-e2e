"""What is known about an item before anyone rates it: genres and release year."""

from __future__ import annotations

import numpy as np

from recsys.core.types import Catalogue


def content_features(catalogue: Catalogue) -> np.ndarray:
    """Items x (genres + decades + 1), genre rows scaled to length 1."""
    decade = catalogue.years // 10
    decades = np.arange(decade.min(), decade.max() + 1)
    return np.hstack(
        [catalogue.genre_unit, decade[:, None] == decades, np.ones((len(catalogue), 1))]
    ).astype(np.float32)
