"""Offline evaluation metrics for top-K recommendation with implicit feedback.

Accuracy, per user, from the ranked list `recommended` and the set `relevant` of held-out papers
(binary relevance), averaged over users:
    Precision@K = hits in top K / K
    Recall@K    = hits in top K / |relevant|
    HitRate@K   = 1 if at least one hit in top K
    MRR@K       = 1 / rank of the first hit in top K (0 if none)
    MAP@K       = sum over hit positions r of (hits up to r / r), divided by min(|relevant|, K)
    NDCG@K      = DCG / ideal DCG, DCG = sum over hit positions r of 1 / log2(r + 1)

Beyond accuracy, over all users' top-K lists:
    catalog coverage   = distinct recommended papers / candidate papers
    intra-list div.    = 1 - mean pairwise cosine of the SPECTER2 vectors inside a list
    novelty            = mean of -log2 p(i), p(i) = (train saves of i + 1) / (N_USERS + 1)
                         (add-one smoothing: unsaved papers get a finite, maximal novelty)
"""

from __future__ import annotations

import numpy as np

K_VALUES = (5, 10, 20)
ACCURACY_METRICS = ("Precision", "Recall", "NDCG", "MAP", "MRR", "HitRate")


def accuracy_at_k(recommended: np.ndarray, relevant: set[int], k: int) -> dict[str, float]:
    """All accuracy metrics of one user's ranked list at cutoff k."""
    hits = np.array([paper in relevant for paper in recommended[:k]], dtype=float)
    ranks = np.arange(1, len(hits) + 1)
    n_hits = hits.sum()
    ideal_hits = min(len(relevant), k)

    dcg = (hits / np.log2(ranks + 1)).sum()
    idcg = (1.0 / np.log2(np.arange(1, ideal_hits + 1) + 1)).sum()
    precision_at_hits = np.cumsum(hits) / ranks
    first_hit = np.flatnonzero(hits)
    return {
        "Precision": n_hits / k,
        "Recall": n_hits / len(relevant),
        "NDCG": dcg / idcg,
        "MAP": (precision_at_hits * hits).sum() / ideal_hits,
        "MRR": 1.0 / (first_hit[0] + 1) if len(first_hit) else 0.0,
        "HitRate": float(n_hits > 0),
    }


def user_accuracy(recommended: np.ndarray, relevant: set[int], k_values=K_VALUES) -> dict[str, float]:
    """{'NDCG@10': ..., ...} for every metric and cutoff, from one list of length max(k_values)."""
    row = {}
    for k in k_values:
        for metric, value in accuracy_at_k(recommended, relevant, k).items():
            row[f"{metric}@{k}"] = value
    return row


def intra_list_diversity(recommended: np.ndarray, embeddings: np.ndarray) -> float:
    """1 - mean pairwise cosine between the (L2-normalised) vectors of the listed papers."""
    vectors = embeddings[recommended]
    n = len(vectors)
    if n < 2:
        return 0.0
    similarity = vectors @ vectors.T
    mean_pairwise = (similarity.sum() - np.trace(similarity)) / (n * (n - 1))
    return float(1.0 - mean_pairwise)


def self_information(train_counts: np.ndarray, n_users: int) -> np.ndarray:
    """-log2 p(i) per paper with add-one smoothing; higher = less popular = more novel."""
    return -np.log2((train_counts + 1.0) / (n_users + 1.0))


def catalog_coverage(lists: list[np.ndarray], n_candidates: int) -> float:
    """Share of the candidate catalogue that appears in at least one list."""
    return len(np.unique(np.concatenate(lists))) / n_candidates
