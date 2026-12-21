"""Hybrid scorer (stage 2a): fuse the four generators into one explainable score.

1. Candidate generation: each generator (TF-IDF, SPECTER2, item-KNN, ALS) proposes its top-200
   papers for the user (train papers and their confirmed twins excluded, engine/duplicates.py); the candidates are the union (~400-700 papers).
2. Per-user min-max normalisation of each strategy's score over the candidates, so the four scales
   (cosines, co-occurrence sums, dot products) become comparable 0-1 values.
   "Missing" = the strategy cannot score that paper: collaborative strategies (item-KNN, ALS) know
   nothing about a paper with no train interaction (e.g. a cold-start paper), so their normalised
   score is set to 0 there instead of an arbitrary mid-range value.
3. hybrid = w_tfidf*tfidf + w_specter2*specter2 + w_itemknn*itemknn + w_als*als, with weights >= 0
   summing to 1, tuned on VAL by grid search (step 0.1, 286 combinations) for NDCG@10.

Each weighted term is kept per paper: it is the "contribution bar" shown to the user, so the hybrid
is explainable by construction (the bar segments add up to the score).
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from engine.base import Recommender, top_k

COMPONENT_KEYS = ("tfidf", "specter2", "itemknn", "als")
COLLABORATIVE_KEYS = ("itemknn", "als")
N_CANDIDATES_PER_GENERATOR = 200
EXTRA_PER_GROUP = 10                 # papers each generator adds per boosted topic


@dataclass
class CandidateTable:
    """The candidates of one user and their normalised score per strategy."""

    paper_ids: np.ndarray   # (n,) candidate paper_ids, sorted
    normalized: np.ndarray  # (n, 4) min-max scores in COMPONENT_KEYS order, 0 where missing

    def components(self, weights: np.ndarray) -> np.ndarray:
        """(n, 4) weighted parts: the contribution bar of every candidate."""
        return self.normalized * weights

    def hybrid_scores(self, weights: np.ndarray) -> np.ndarray:
        return self.normalized @ weights


def min_max(values: np.ndarray, available: np.ndarray) -> np.ndarray:
    """Scale the available values to [0, 1]; unavailable ones (and a constant column) become 0."""
    result = np.zeros(len(values), dtype=np.float64)
    if available.any():
        low, high = values[available].min(), values[available].max()
        if high > low:
            result[available] = (values[available] - low) / (high - low)
    return result


def weight_grid(step: float = 0.1, n_components: int = len(COMPONENT_KEYS)) -> np.ndarray:
    """All weight vectors with entries in {0, step, 2*step, ...} summing to 1: (286, 4) for step 0.1."""
    units = round(1 / step)
    combos = [c for c in itertools.product(range(units + 1), repeat=n_components) if sum(c) == units]
    return np.array(combos, dtype=np.float64) / units


class HybridRecommender(Recommender):
    """Weighted fusion of already-fitted generators over their top-200 candidates."""

    name = "Hybrid"

    def __init__(
        self,
        generators: dict[str, Recommender],
        weights: dict[str, float] | None = None,
        n_candidates: int = N_CANDIDATES_PER_GENERATOR,
    ) -> None:
        assert tuple(generators) == COMPONENT_KEYS, f"generators must be given in order {COMPONENT_KEYS}"
        self.generators = generators
        self.n_candidates = n_candidates
        self.set_weights(weights or {key: 0.25 for key in COMPONENT_KEYS})
        self._cache: dict | None = None

    # ----------------------------------------------------------------- fitting
    def _fit(self, train: pd.DataFrame) -> None:
        """The generators are fitted beforehand; here we only learn which papers CF can score."""
        train_counts = np.asarray(self.train_matrix.sum(axis=0)).ravel()
        self.cf_can_score = train_counts > 0

    def set_weights(self, weights: dict[str, float]) -> None:
        values = np.array([weights[key] for key in COMPONENT_KEYS], dtype=np.float64)
        assert (values >= 0).all() and abs(values.sum() - 1) < 1e-9, "weights must be >= 0 and sum to 1"
        self.weights = values

    def weights_dict(self) -> dict[str, float]:
        return {key: round(float(w), 4) for key, w in zip(COMPONENT_KEYS, self.weights)}

    def enable_cache(self) -> None:
        """Remember candidate tables per (user, candidate_mask) during an offline evaluation run."""
        self._cache = {}

    # --------------------------------------------------------------- candidates
    def candidate_table(self, user_id: int, candidate_mask: np.ndarray | None = None,
                        extra_groups: list[np.ndarray] | None = None) -> CandidateTable:
        """Union of each generator's top-n (train papers excluded) with normalised scores.

        extra_groups: boolean paper masks (e.g. one per boosted topic) that must also be represented.
        """
        if extra_groups:
            raw_scores = {key: generator.score(user_id) for key, generator in self.generators.items()}
            return self._build_table(raw_scores, self.excluded_items(user_id), candidate_mask, extra_groups)
        cache_key = (user_id, None if candidate_mask is None else id(candidate_mask))
        if self._cache is not None and cache_key in self._cache:
            return self._cache[cache_key]
        raw_scores = {key: generator.score(user_id) for key, generator in self.generators.items()}
        table = self._build_table(raw_scores, self.excluded_items(user_id), candidate_mask)
        if self._cache is not None:
            self._cache[cache_key] = table
        return table

    def candidate_table_for_library(self, library: np.ndarray, candidate_mask: np.ndarray | None = None,
                                    extra_groups: list[np.ndarray] | None = None) -> CandidateTable:
        """The same table for an explicit library (portal users): every generator uses score_library()."""
        library = np.asarray(library, dtype=np.int64)
        raw_scores = {key: generator.score_library(library) for key, generator in self.generators.items()}
        return self._build_table(raw_scores, self.twins.expand(library), candidate_mask, extra_groups)

    def _build_table(self, raw_scores: dict[str, np.ndarray], seen: np.ndarray,
                     candidate_mask: np.ndarray | None,
                     extra_groups: list[np.ndarray] | None = None) -> CandidateTable:
        """Candidates = union of each generator's top-n eligible papers; columns = min-max scores.

        Each extra group adds every generator's best EXTRA_PER_GROUP papers of that group. The min-max
        range still comes from the regular candidates, so adding a group never changes their scores;
        the added papers are scaled with the same range and clipped to [0, 1].
        """
        proposed, extra = [], []
        for key in COMPONENT_KEYS:
            eligible = raw_scores[key].astype(np.float64, copy=True)
            raw_scores[key] = eligible.copy()
            eligible[seen] = -np.inf
            if candidate_mask is not None:
                eligible[~candidate_mask] = -np.inf
            if key in COLLABORATIVE_KEYS:
                eligible[~self.cf_can_score] = -np.inf  # CF has no opinion on never-saved papers
            if np.isfinite(eligible).any():
                proposed.append(top_k(eligible, self.n_candidates))
            for group in extra_groups or []:
                in_group = np.where(group, eligible, -np.inf)
                if np.isfinite(in_group).any():
                    extra.append(top_k(in_group, EXTRA_PER_GROUP))

        paper_ids = np.unique(np.concatenate(proposed)) if proposed else np.array([], dtype=np.int64)
        columns = []
        for key in COMPONENT_KEYS:
            if key in COLLABORATIVE_KEYS:
                available = self.cf_can_score[paper_ids]
            else:
                available = np.ones(len(paper_ids), dtype=bool)
            columns.append(min_max(raw_scores[key][paper_ids], available))
        table = CandidateTable(paper_ids=paper_ids, normalized=np.column_stack(columns) if columns else np.zeros((0, 4)))
        added = np.setdiff1d(np.concatenate(extra), paper_ids) if extra else np.array([], dtype=np.int64)
        return self._append_papers(table, raw_scores, added) if len(added) else table

    def _append_papers(self, table: CandidateTable, raw_scores: dict[str, np.ndarray], added: np.ndarray) -> CandidateTable:
        """Add papers to a table, scaled with the table's own min-max range and clipped to [0, 1]."""
        columns = []
        for key in COMPONENT_KEYS:
            can_score = self.cf_can_score if key in COLLABORATIVE_KEYS else np.ones(len(self.cf_can_score), dtype=bool)
            base = raw_scores[key][table.paper_ids[can_score[table.paper_ids]]]
            span = base.max() - base.min() if len(base) else 0.0
            scaled = np.clip((raw_scores[key][added] - base.min()) / span, 0, 1) if span > 0 else np.zeros(len(added))
            columns.append(np.where(can_score[added], scaled, 0.0))
        return CandidateTable(paper_ids=np.concatenate([table.paper_ids, added]),
                              normalized=np.vstack([table.normalized, np.column_stack(columns)]))

    def recommend_for_library(self, library, k=10, candidate_mask=None) -> np.ndarray:
        table = self.candidate_table_for_library(library, candidate_mask)
        if len(table.paper_ids) == 0:
            return np.array([], dtype=np.int64)
        return table.paper_ids[top_k(table.hybrid_scores(self.weights), k)]

    # ----------------------------------------------------------- Recommender API
    def score(self, user_id: int) -> np.ndarray:
        """Hybrid score for the candidates; every other paper gets -inf (never recommended)."""
        table = self.candidate_table(user_id)
        scores = np.full(self.train_matrix.shape[1], -np.inf)
        scores[table.paper_ids] = table.hybrid_scores(self.weights)
        return scores

    def recommend(self, user_id, k=10, exclude_seen=True, candidate_mask=None) -> np.ndarray:
        table = self.candidate_table(user_id, candidate_mask)
        if len(table.paper_ids) == 0:
            return np.array([], dtype=np.int64)
        order = top_k(table.hybrid_scores(self.weights), k)
        return table.paper_ids[order]

    def artifact_nbytes(self) -> int:
        return sum(generator.artifact_nbytes() for generator in self.generators.values())

    def save_weights(self, path: Path, tuning: list[dict] | None = None) -> None:
        payload = {"weights": self.weights_dict(), "n_candidates_per_generator": self.n_candidates,
                   "normalization": "per-user min-max over candidates; 0 where a strategy cannot score"}
        if tuning:
            payload["top_combinations_val_ndcg10"] = tuning[:10]
        path.write_text(json.dumps(payload, indent=2))


# --------------------------------------------------------------------------- #
# Weight tuning
# --------------------------------------------------------------------------- #
def tune_weights(
    tables: list[CandidateTable],
    relevant_sets: list[set[int]],
    k: int = 10,
    step: float = 0.1,
) -> tuple[dict[str, float], list[dict]]:
    """Grid-search the weights for mean NDCG@k over users.

    For one user, `normalized @ grid.T` scores every candidate under all 286 weight vectors at once;
    the top-k of each column gives that combination's list. Returns the best weights and all
    combinations sorted by NDCG@k.
    """
    grid = weight_grid(step)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    total_ndcg = np.zeros(len(grid))
    for table, relevant in zip(tables, relevant_sets):
        n = len(table.paper_ids)
        if n == 0 or not relevant:
            continue
        k_eff = min(k, n)
        scores = table.normalized @ grid.T                              # (n, n_combos)
        top = np.argpartition(-scores, k_eff - 1, axis=0)[:k_eff]       # unordered top-k per column
        top_scores = np.take_along_axis(scores, top, axis=0)
        order = np.argsort(-top_scores, axis=0, kind="stable")
        ranked = np.take_along_axis(top, order, axis=0)                 # (k_eff, n_combos)
        hits = np.isin(table.paper_ids[ranked], list(relevant))
        dcg = (hits * discounts[:k_eff, None]).sum(axis=0)
        idcg = discounts[: min(len(relevant), k)].sum()
        total_ndcg += dcg / idcg
    mean_ndcg = total_ndcg / len(tables)
    ranking = np.argsort(-mean_ndcg, kind="stable")
    results = [
        {**{key: round(float(w), 1) for key, w in zip(COMPONENT_KEYS, grid[i])}, f"NDCG@{k}": float(mean_ndcg[i])}
        for i in ranking
    ]
    best = {key: float(w) for key, w in zip(COMPONENT_KEYS, grid[ranking[0]])}
    return best, results
