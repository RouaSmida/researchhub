"""The common interface of every recommendation strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from engine.data import user_item_matrix
from engine.duplicates import NO_TWINS, Twins


class Recommender:
    """Base class: subclasses implement _fit() and score().

    fit(train) stores the binary user-item matrix of the TRAIN split (used to exclude papers the
    user already saved) and then calls the subclass's _fit(). score(user_id) returns one float per
    paper (shape N_PAPERS), higher meaning more relevant. recommend() turns scores into a top-k list.
    """

    name = "base"
    twins: Twins = NO_TWINS   # confirmed duplicates; set model.twins = load_twins() to apply the rule

    def fit(self, train: pd.DataFrame) -> "Recommender":
        self.train_matrix = user_item_matrix(train)
        self._fit(train)
        return self

    def _fit(self, train: pd.DataFrame) -> None:
        raise NotImplementedError

    def score(self, user_id: int) -> np.ndarray:
        raise NotImplementedError

    def score_library(self, library: np.ndarray) -> np.ndarray:
        """Scores for an explicit library of paper_ids (a portal user, or a dataset user plus portal saves).

        Gives the same profile as score(user_id) when library is the user's train library
        (ALS is the exception: it folds the user in again from the item factors).
        """
        raise NotImplementedError

    def recommend_for_library(
        self,
        library: np.ndarray,
        k: int = 10,
        candidate_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Like recommend(), for an explicit library; the library papers themselves are excluded."""
        scores = self.score_library(library).astype(np.float64, copy=True)
        if candidate_mask is not None:
            scores[~candidate_mask] = -np.inf
        scores[self.twins.expand(library)] = -np.inf
        return top_k(scores, k)

    def seen_items(self, user_id: int) -> np.ndarray:
        """paper_ids the user saved in train."""
        row = self.train_matrix[user_id]
        return row.indices

    def excluded_items(self, user_id: int) -> np.ndarray:
        """What is never recommended to the user: the train papers and their confirmed twins."""
        return self.twins.expand(self.seen_items(user_id))

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_seen: bool = True,
        candidate_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the k best paper_ids for the user, best first.

        exclude_seen removes the user's train papers and their twins; candidate_mask (bool, shape N_PAPERS) restricts
        the ranking to a subset, e.g. warm papers only or cold papers only.
        """
        scores = self.score(user_id).astype(np.float64, copy=True)
        if candidate_mask is not None:
            scores[~candidate_mask] = -np.inf
        if exclude_seen:
            scores[self.excluded_items(user_id)] = -np.inf
        return top_k(scores, k)

    def artifact_nbytes(self) -> int:
        """Memory of the fitted model (arrays and sparse matrices only)."""
        return 0


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest finite scores, sorted best first (ties broken by lower paper_id)."""
    k = min(k, int(np.isfinite(scores).sum()))
    candidates = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
    order = np.lexsort((candidates, -scores[candidates]))
    return candidates[order][:k]


def nbytes(*objects) -> int:
    """Total memory of numpy arrays and scipy sparse matrices (other objects count as 0)."""
    total = 0
    for obj in objects:
        if isinstance(obj, np.ndarray):
            total += obj.nbytes
        elif sparse.issparse(obj):
            obj = obj.tocsr()
            total += obj.data.nbytes + obj.indices.nbytes + obj.indptr.nbytes
    return total
