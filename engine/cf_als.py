"""Collaborative strategy G3b: Alternating Least Squares for implicit feedback (Hu, Koren, Volinsky 2008).

Each user u and paper i get a vector of `factors` numbers. ALS minimises
    sum over all (u, i) of c_ui * (p_ui - x_u . y_i)^2 + regularization * (|x_u|^2 + |y_i|^2)
where p_ui = 1 if u saved i (else 0) and the confidence c_ui = 1 + alpha * p_ui, so an observed
save weighs 1 + alpha times more than a missing one (missing != disliked).
It alternates between solving all user vectors and all paper vectors in closed form.
score(user, i) = x_u . y_i. Papers with no train interaction get a near-zero vector.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from implicit.cpu.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits

from engine.base import Recommender, nbytes


class AlsRecommender(Recommender):
    """implicit's ALS on the binary train matrix."""

    name = "ALS"

    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.01,
        iterations: int = 20,
        alpha: float = 40.0,
        seed: int = 42,
    ) -> None:
        self.params = {"factors": factors, "regularization": regularization, "iterations": iterations, "alpha": alpha}
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            alpha=alpha,
            random_state=seed,
        )

    def _fit(self, train: pd.DataFrame) -> None:
        # implicit runs its own threads; a multi-threaded BLAS underneath only slows it down.
        with threadpool_limits(limits=1, user_api="blas"):
            self.model.fit(self.train_matrix, show_progress=False)
        self.user_factors = np.asarray(self.model.user_factors, dtype=np.float32)
        self.item_factors = np.asarray(self.model.item_factors, dtype=np.float32)

    def score(self, user_id: int) -> np.ndarray:
        return self.item_factors @ self.user_factors[user_id]

    def artifact_nbytes(self) -> int:
        return nbytes(self.user_factors, self.item_factors)

    def save(self, path: Path) -> None:
        np.savez(path, user_factors=self.user_factors, item_factors=self.item_factors, **self.params)
