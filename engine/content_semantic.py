"""Content-based strategy G2: SPECTER2 embeddings + multi-interest user profiles.

Encoding (offline, once; see pipeline/build_embeddings.py)
    input  = title + tokenizer.sep_token + abstract, truncated to 512 WordPiece tokens
    model  = allenai/specter2_base with the "allenai/specter2" proximity adapter (adapters library),
             the adapter trained to place papers that cite each other close together
    vector = the [CLS] token of the last layer (768 dims), L2-normalised so dot product = cosine

Scoring
    Each user's train-paper vectors are clustered with k-means, k = min(4, 1 + n_items // 15),
    so a researcher with several subjects keeps one centroid per subject instead of one blurred mean.
    score(paper) = max over the user's centroids of cosine(centroid, paper).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from engine.base import Recommender, nbytes
from engine.data import ARTIFACTS_DIR

BASE_MODEL = "allenai/specter2_base"
PROXIMITY_ADAPTER = "allenai/specter2"
MAX_LENGTH = 512
EMBEDDINGS_PATH = ARTIFACTS_DIR / "specter2_embeddings.npy"
FAISS_INDEX_PATH = ARTIFACTS_DIR / "specter2.faiss"
MAX_INTERESTS = 4
ITEMS_PER_EXTRA_INTEREST = 15
SEED = 42


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
def load_specter2():
    """Return (tokenizer, model) with the proximity adapter active, in eval mode."""
    from adapters import AutoAdapterModel  # heavy imports kept local: scoring does not need torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoAdapterModel.from_pretrained(BASE_MODEL)
    model.load_adapter(PROXIMITY_ADAPTER, source="hf", load_as="proximity", set_active=True)
    model.eval()
    return tokenizer, model


def specter2_inputs(titles: list[str], abstracts: list[str], sep_token: str) -> list[str]:
    """title + [SEP] + abstract, the input format SPECTER2 was trained on."""
    return [f"{title}{sep_token}{abstract or ''}" for title, abstract in zip(titles, abstracts)]


def encode(texts: list[str], tokenizer, model, batch_size: int = 16) -> np.ndarray:
    """Encode texts into L2-normalised [CLS] vectors, float32 of shape (len(texts), 768)."""
    import torch

    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(
                texts[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
                return_token_type_ids=False,
            )
            cls_vectors = model(**inputs).last_hidden_state[:, 0, :]
            vectors.append(torch.nn.functional.normalize(cls_vectors, dim=1).numpy())
    return np.vstack(vectors).astype(np.float32)


def build_faiss_index(embeddings: np.ndarray):
    """Exact inner-product index; on L2-normalised vectors inner product = cosine."""
    import faiss

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
    return index


def load_embeddings() -> np.ndarray:
    return np.load(EMBEDDINGS_PATH)


def center_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Subtract the corpus mean vector and re-normalise.

    SPECTER2 vectors are anisotropic: they share a common direction, so even two random papers
    have cosine ~0.82 (and 66% of all pairs exceed 0.80). After centering, random pairs average 0
    and a paper's nearest neighbour sits around 0.70, so a similarity threshold or an MMR
    penalty measures real closeness. Rankings by similarity to ONE query barely change; the
    absolute values (thresholds, penalties) become meaningful.
    """
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    return (centered / np.linalg.norm(centered, axis=1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Recommender
# --------------------------------------------------------------------------- #
def n_interests(n_items: int) -> int:
    """k = min(4, 1 + n_items // 15): 1 centroid under 15 papers, up to 4 for big libraries."""
    return min(MAX_INTERESTS, 1 + n_items // ITEMS_PER_EXTRA_INTEREST)


def interest_centroids(vectors: np.ndarray, seed: int = SEED) -> np.ndarray:
    """k-means centroids of one user's paper vectors, L2-normalised, shape (k, 768)."""
    k = n_interests(len(vectors))
    if k == 1:
        centroids = vectors.mean(axis=0, keepdims=True)
    else:
        centroids = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(vectors).cluster_centers_
    return centroids / np.linalg.norm(centroids, axis=1, keepdims=True)


class Specter2Recommender(Recommender):
    """Multi-interest SPECTER2 profile; score = max cosine over the user's centroids."""

    name = "SPECTER2"

    def __init__(self, embeddings: np.ndarray | None = None) -> None:
        self.embeddings = embeddings if embeddings is not None else load_embeddings()

    def _fit(self, train: pd.DataFrame) -> None:
        """Keep each user's train papers; centroids are computed on first use and cached
        (same result as computing them all up front, but the API starts in seconds)."""
        # Sorted paper_ids: k-means depends on row order, so both paths use one canonical order
        # (the frozen train split is already sorted by user and paper, so results are unchanged).
        self.train_libraries = {int(user_id): np.sort(papers.to_numpy())
                                for user_id, papers in train.groupby("user_id")["paper_id"]}
        self.user_centroids: dict[int, np.ndarray] = {}

    def score(self, user_id: int) -> np.ndarray:
        if user_id not in self.user_centroids:
            self.user_centroids[user_id] = interest_centroids(self.embeddings[self.train_libraries[user_id]])
        similarities = self.embeddings @ self.user_centroids[user_id].T  # (N_PAPERS, k)
        return similarities.max(axis=1)

    def score_library(self, library: np.ndarray) -> np.ndarray:
        """Same multi-interest profile, built from an explicit library."""
        if len(library) == 0:
            return np.zeros(len(self.embeddings), dtype=np.float32)
        centroids = interest_centroids(self.embeddings[np.sort(np.asarray(library))])
        return (self.embeddings @ centroids.T).max(axis=1)

    def artifact_nbytes(self) -> int:
        return nbytes(self.embeddings, *self.user_centroids.values())
