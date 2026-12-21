"""Side-by-side comparison of strategies for one user (feeds the XAI Lab)."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from engine.base import Recommender


def jaccard(a: list[int], b: list[int]) -> float:
    """|A ∩ B| / |A ∪ B| of two recommendation lists (1 = same papers, 0 = nothing in common)."""
    union = set(a) | set(b)
    return len(set(a) & set(b)) / len(union) if union else 0.0


def compare_strategies(
    user_id: int,
    strategies: dict[str, Recommender],
    k: int = 10,
    candidate_mask: np.ndarray | None = None,
    library: np.ndarray | None = None,
) -> dict:
    """Top-k of every strategy for the user, plus the pairwise Jaccard overlap of the lists.

    strategies: e.g. {"TF-IDF": ..., "SPECTER2": ..., "ItemKNN": ..., "ALS": ..., "Hybrid": ...}
    library: explicit library for portal users (default: the user's train papers).
    """
    lists = {}
    for name, model in strategies.items():
        if library is None:
            ranked = model.recommend(user_id, k, exclude_seen=True, candidate_mask=candidate_mask)
        else:
            ranked = model.recommend_for_library(library, k, candidate_mask=candidate_mask)
        lists[name] = [int(p) for p in ranked]
    return {"user_id": user_id, "k": k, **compare_lists(lists)}


def compare_lists(lists: dict[str, list[int]]) -> dict:
    """The lists, the Jaccard overlap of every pair, and in how many lists each paper appears."""
    overlap = [
        {"a": a, "b": b, "jaccard": round(jaccard(lists[a], lists[b]), 3), "shared": sorted(set(lists[a]) & set(lists[b]))}
        for a, b in combinations(lists, 2)
    ]
    in_how_many = {}
    for papers in lists.values():
        for paper in papers:
            in_how_many[paper] = in_how_many.get(paper, 0) + 1
    return {"lists": lists, "overlap": overlap, "paper_in_n_lists": in_how_many}
