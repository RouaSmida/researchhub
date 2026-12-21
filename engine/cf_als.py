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
from scipy import sparse
from implicit.cpu.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits

from engine.base import Recommender, nbytes
from engine.data import user_item_matrix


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

    def score_library(self, library: np.ndarray) -> np.ndarray:
        """Fold-in: implicit's recalculate_user solves the user vector for this library from the
        fixed item factors (one least-squares step, no retraining), then scores every paper."""
        if len(library) == 0:
            return np.zeros(self.item_factors.shape[0], dtype=np.float32)
        row = sparse.csr_matrix((np.ones(len(library), dtype=np.float32), (np.zeros(len(library), dtype=np.int64),
                                np.asarray(library, dtype=np.int64))), shape=(1, self.item_factors.shape[0]))
        with threadpool_limits(limits=1, user_api="blas"):
            user_vector = self.model.recalculate_user(0, row)
        return self.item_factors @ np.asarray(user_vector, dtype=np.float32)

    def artifact_nbytes(self) -> int:
        return nbytes(self.user_factors, self.item_factors)

    def save(self, path: Path) -> None:
        np.savez(path, user_factors=self.user_factors, item_factors=self.item_factors, **self.params)

    @classmethod
    def load(cls, path: Path, train: pd.DataFrame) -> "AlsRecommender":
        """Rebuild a fitted model from als_model.npz (no refit; train gives the seen papers)."""
        saved = np.load(path)
        model = cls(factors=int(saved["factors"]), regularization=float(saved["regularization"]),
                    iterations=int(saved["iterations"]), alpha=float(saved["alpha"]))
        model.train_matrix = user_item_matrix(train)
        model.user_factors, model.item_factors = saved["user_factors"], saved["item_factors"]
        model.model.user_factors, model.model.item_factors = model.user_factors, model.item_factors  # for fold-in
        return model
