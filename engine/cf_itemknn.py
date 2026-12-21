"""Collaborative strategy G3a: item-based k-nearest neighbours on the TRAIN user-item matrix.

similarity(i, j) = cosine between the columns of papers i and j in the binary user-item matrix,
i.e. (number of users who saved both) / sqrt(saves of i x saves of j).
Each paper keeps only its 100 most similar papers (pruning: O(N x 100) memory instead of O(N^2)).
score(user, j) = sum over the user's train papers i of similarity(i, j), counted when j is one
of i's 100 neighbours: "researchers who saved what you saved also saved j".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from engine.base import Recommender, nbytes
from engine.data import user_item_matrix


def keep_top_k_per_row(matrix: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    """Keep the k largest values of every row of a CSR matrix, drop the rest."""
    rows, cols, values = [], [], []
    for row in range(matrix.shape[0]):
        start, end = matrix.indptr[row], matrix.indptr[row + 1]
        row_values = matrix.data[start:end]
        row_cols = matrix.indices[start:end]
        if len(row_values) > k:
            keep = np.argpartition(-row_values, k - 1)[:k]
            row_values, row_cols = row_values[keep], row_cols[keep]
        rows.append(np.full(len(row_values), row, dtype=np.int32))
        cols.append(row_cols)
        values.append(row_values)
    return sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=matrix.shape
    )


class ItemKnnRecommender(Recommender):
    """Item-item cosine similarity, top-100 neighbours per paper."""

    name = "ItemKNN"

    def __init__(self, n_neighbors: int = 100) -> None:
        self.n_neighbors = n_neighbors

    def _fit(self, train: pd.DataFrame) -> None:
        item_vectors = normalize(self.train_matrix.T.tocsr())  # (N_PAPERS, N_USERS), unit rows
        similarity = (item_vectors @ item_vectors.T).tocsr()   # cosine between papers
        similarity.setdiag(0)                                  # a paper is not its own neighbour
        similarity.eliminate_zeros()
        self.neighbors = keep_top_k_per_row(similarity, self.n_neighbors).astype(np.float32)

    def score(self, user_id: int) -> np.ndarray:
        return (self.train_matrix[user_id] @ self.neighbors).toarray().ravel()

    def score_library(self, library: np.ndarray) -> np.ndarray:
        """Sum of the neighbour rows of the library papers (same formula as score())."""
        indicator = np.zeros(self.neighbors.shape[0], dtype=np.float32)
        indicator[library] = 1.0
        return np.asarray(self.neighbors.T @ indicator).ravel()

    def artifact_nbytes(self) -> int:
        return nbytes(self.neighbors)

    def save(self, path: Path) -> None:
        sparse.save_npz(path, self.neighbors)

    @classmethod
    def load(cls, path: Path, train: pd.DataFrame) -> "ItemKnnRecommender":
        """Rebuild from itemknn_topk.npz (no refit; train gives each user's papers)."""
        neighbors = sparse.load_npz(path).tocsr().astype(np.float32)
        model = cls(n_neighbors=int(np.diff(neighbors.indptr).max()))
        model.train_matrix = user_item_matrix(train)
        model.neighbors = neighbors
        return model
