"""Reference baselines every real strategy must beat: Random and MostPopular (from TRAIN only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from engine.base import Recommender, nbytes
from engine.data import N_PAPERS


class RandomRecommender(Recommender):
    """Uniform random scores; seeded per user, so the same user always gets the same list."""

    name = "Random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def _fit(self, train: pd.DataFrame) -> None:
        pass  # nothing to learn

    def score(self, user_id: int) -> np.ndarray:
        return np.random.default_rng(self.seed + user_id).random(N_PAPERS)


class MostPopularRecommender(Recommender):
    """Score = number of TRAIN users who saved the paper; the same list for everybody."""

    name = "MostPopular"

    def _fit(self, train: pd.DataFrame) -> None:
        self.popularity = np.asarray(self.train_matrix.sum(axis=0)).ravel().astype(np.float32)

    def score(self, user_id: int) -> np.ndarray:
        return self.popularity

    def artifact_nbytes(self) -> int:
        return nbytes(self.popularity)

    def save(self, path: Path) -> None:
        """popularity.json: {paper_id: train save count} for papers saved at least once."""
        counts = {int(i): int(c) for i, c in enumerate(self.popularity) if c > 0}
        path.write_text(json.dumps(counts))
