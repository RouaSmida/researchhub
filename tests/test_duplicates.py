"""Confirmed twins are never recommended, by single strategies and by the hybrid (synthetic data)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.base import Recommender
from engine.duplicates import NO_TWINS, Twins


def test_twins_lookup_is_symmetric_and_skips_papers_already_given():
    twins = Twins(np.array([[1, 5], [2, 9]]))
    assert twins.twins_of([5]).tolist() == [1]
    assert twins.twins_of([1, 2]).tolist() == [5, 9]
    assert twins.twins_of([1, 5]).tolist() == []          # both editions already in the library
    assert sorted(twins.expand([2, 3]).tolist()) == [2, 3, 9]
    assert NO_TWINS.expand([4]).tolist() == [4]


class FixedScores(Recommender):
    """Every user gets the same scores: paper 0 best, then 1, 2, ..."""

    name = "fixed"

    def _fit(self, train: pd.DataFrame) -> None:
        self.n = self.train_matrix.shape[1]

    def score(self, user_id: int) -> np.ndarray:
        return np.linspace(1, 0, self.n)

    def score_library(self, library: np.ndarray) -> np.ndarray:
        return self.score(0)


def test_recommend_skips_the_twin_of_a_library_paper():
    model = FixedScores().fit(pd.DataFrame({"user_id": [0], "paper_id": [3]}))
    assert model.recommend(0, 3).tolist() == [0, 1, 2]
    model.twins = Twins(np.array([[3, 0]]))                # paper 0 is the twin of paper 3
    assert model.recommend(0, 3).tolist() == [1, 2, 4]
    assert model.recommend_for_library(np.array([3]), 3).tolist() == [1, 2, 4]
