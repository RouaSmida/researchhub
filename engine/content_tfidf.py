"""Content-based strategy G1: TF-IDF over title + abstract, cosine to the user's mean profile.

Vectoriser: unigrams + bigrams, English stop words, sublinear tf (1 + log tf), at most 50,000
features, terms in at least 2 papers. Each paper row is L2-normalised by scikit-learn.
User profile: the mean of the TF-IDF vectors of the user's TRAIN papers, L2-normalised.
Score: cosine(profile, paper) = dot product of the two unit vectors.

The vectoriser is fitted on the text of all papers. Text is an item feature, not an interaction,
so this does not leak evaluation data, and it lets cold-start papers be scored at all.
`extra_text` (one string per paper) supports the tag ablation: tags appended to the text.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from engine.base import Recommender, nbytes
from engine.data import user_item_matrix


def make_vectorizer() -> TfidfVectorizer:
    """The one TF-IDF configuration used everywhere (recommender, topic names, cold-start text)."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        max_features=50_000,
        min_df=2,
        dtype=np.float32,
    )


class TfidfRecommender(Recommender):
    """TF-IDF cosine between each paper and the mean of the user's train papers."""

    name = "TF-IDF"

    def __init__(self, texts: list[str], extra_text: list[str] | None = None, name: str | None = None) -> None:
        if extra_text is not None:
            texts = [f"{text} {extra}" for text, extra in zip(texts, extra_text)]
        self.texts = texts
        if name:
            self.name = name
        self.vectorizer = make_vectorizer()

    def _fit(self, train: pd.DataFrame) -> None:
        self.paper_vectors = self.vectorizer.fit_transform(self.texts).tocsr()  # (N_PAPERS, n_terms)
        self._build_profiles()

    def _build_profiles(self) -> None:
        """User profiles from the fitted paper vectors and the train matrix."""
        # Mean of each user's train-paper vectors = (row-normalised user-item matrix) @ paper vectors.
        library_sizes = np.asarray(self.train_matrix.sum(axis=1)).ravel()
        averaging = sparse.diags(1.0 / np.maximum(library_sizes, 1)) @ self.train_matrix
        self.user_profiles = normalize(averaging @ self.paper_vectors).tocsr()  # (N_USERS, n_terms)
        self.paper_vectors_t = self.paper_vectors.T.tocsr()  # (n_terms, N_PAPERS) for fast scoring

    def score(self, user_id: int) -> np.ndarray:
        profile = self.user_profiles[user_id]  # sparse (1, n_terms)
        return (profile @ self.paper_vectors_t).toarray().ravel()

    def score_library(self, library: np.ndarray) -> np.ndarray:
        """Cosine to the L2-normalised mean of the library's paper vectors (same profile as score())."""
        if len(library) == 0:
            return np.zeros(self.paper_vectors.shape[0], dtype=np.float32)
        profile = normalize(sparse.csr_matrix(self.paper_vectors[library].mean(axis=0)))
        return (profile @ self.paper_vectors_t).toarray().ravel()

    @classmethod
    def load(cls, directory: Path, train: pd.DataFrame, prefix: str = "tfidf") -> "TfidfRecommender":
        """Rebuild from tfidf_vectorizer.joblib + tfidf_matrix.npz without refitting the vocabulary."""
        model = cls.__new__(cls)
        model.texts = []
        model.vectorizer = joblib.load(directory / f"{prefix}_vectorizer.joblib")
        model.paper_vectors = sparse.load_npz(directory / f"{prefix}_matrix.npz").tocsr()
        model.train_matrix = user_item_matrix(train)
        model._build_profiles()
        return model

    def profile_keywords(self, user_id: int, n: int = 10) -> list[str]:
        """The n terms with the highest weight in the user's profile (used later by explanations)."""
        profile = self.user_profiles[user_id]
        top = profile.indices[np.argsort(-profile.data)[:n]]
        terms = self.vectorizer.get_feature_names_out()
        return [terms[i] for i in top]

    def artifact_nbytes(self) -> int:
        return nbytes(self.paper_vectors, self.user_profiles)

    def save(self, directory: Path, prefix: str = "tfidf") -> None:
        """tfidf_vectorizer.joblib + tfidf_matrix.npz (paper vectors, row = paper_id)."""
        joblib.dump(self.vectorizer, directory / f"{prefix}_vectorizer.joblib")
        sparse.save_npz(directory / f"{prefix}_matrix.npz", self.paper_vectors)
