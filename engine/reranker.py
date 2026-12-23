"""Re-ranker (stage 2b): turn hybrid candidates into the final top-K for one of the five modes.

Modes (one function, `mode` argument):
- interest  : hybrid score as is.
- diversity : MMR. Each next pick maximises  lambda * relevance - (1 - lambda) * max cosine to
              the papers already picked (mean-centred SPECTER2 vectors, see
              content_semantic.center_embeddings); lambda = 1.0 is pure relevance.
              Plus a cap of 3 papers per topic.
- discovery : papers whose topic is NOT one of the user's top topics but whose parent IS one of
              the user's parents (sibling topics: new, yet close), ranked by hybrid score;
              if there are too few, the list is filled with interest results.
- trend     : hybrid score + beta * trend_score(topic). The trend scores come from a pluggable
              TrendProvider (a stub returning 0 until OpenAlex years are available).
- cold_start: no history. The profile comes from chosen topics and/or free text: TF-IDF of the
              text, SPECTER2 of the text and the chosen topics' centroids. If neither is usable,
              fall back to the most popular papers within the chosen topics.

Filters (year range, document type, exclude retracted) are a pluggable step that keeps a paper
whenever its metadata is missing, so they are no-ops until OpenAlex metadata arrives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from engine.base import top_k
from engine.content_semantic import center_embeddings
from engine.hybrid import COMPONENT_KEYS, CandidateTable
from engine.topics import NO_TOPIC, TopicAssignment
from engine.venues import TIER

MODES = ("interest", "diversity", "discovery", "trend", "cold_start")
DEFAULT_POOL_SIZE = 100     # MMR re-ranks the best 100 hybrid candidates (discovery uses all of them)
DEFAULT_TOPIC_CAP = 3
DEFAULT_TOP_TOPICS = 3
BOOST_PER_WEIGHT = 0.2      # hybrid scores lie in [0, 1]: weight 1 nudges a topic, weight 5 puts it on top
BOOST_KEY = "interest_boost"  # extra component shown in the contribution bar when the user has boosts


# --------------------------------------------------------------------------- #
# Data objects
# --------------------------------------------------------------------------- #
@dataclass
class RecItem:
    """One recommended paper, with everything the UI and the explainer need."""

    paper_id: int
    final_score: float
    components: dict[str, float]  # weighted parts of the hybrid score (the contribution bar)
    topic_id: int
    mode: str
    reason: str = ""              # e.g. "discovery" or "fill" in discovery mode


@dataclass
class ColdStartProfile:
    """A user without history: chosen topic ids and/or a free-text description."""

    topic_ids: list[int] = field(default_factory=list)
    text: str = ""


@dataclass
class Filters:
    """Optional metadata filters; each is skipped for papers whose metadata is missing,
    except the venue tier, which keeps only papers with a known rank at or above it."""

    year_min: int | None = None
    year_max: int | None = None
    doc_types: list[str] | None = None
    exclude_retracted: bool = False
    max_venue_tier: int | None = None   # "venue rank >= ...": 1 = A*/Q1 ... 4 = C/Q4 (engine/venues.py TIER)

    def keep_mask(self, paper_ids: np.ndarray, metadata: pd.DataFrame | None) -> np.ndarray:
        """True for papers to keep. metadata is indexed by paper_id (columns optional)."""
        keep = np.ones(len(paper_ids), dtype=bool)
        if metadata is None or len(paper_ids) == 0:
            return keep
        rows = metadata.reindex(paper_ids)
        if "publication_year" in rows:
            years = rows["publication_year"].astype("Float64")
            if self.year_min is not None:
                keep &= ~(years < self.year_min).fillna(False).to_numpy(dtype=bool)
            if self.year_max is not None:
                keep &= ~(years > self.year_max).fillna(False).to_numpy(dtype=bool)
        if self.doc_types and "doc_type" in rows:
            known = rows["doc_type"].notna().to_numpy()
            keep &= ~known | rows["doc_type"].isin(self.doc_types).to_numpy()
        if self.exclude_retracted and "is_retracted" in rows:
            keep &= ~rows["is_retracted"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        if self.max_venue_tier is not None:
            # Unlike the other filters, an unknown rank is dropped: the reader asked for ranked venues.
            tiers = rows["venue_rank"].map(TIER) if "venue_rank" in rows else pd.Series(np.nan, index=rows.index)
            keep &= (tiers <= self.max_venue_tier).fillna(False).to_numpy(dtype=bool)
        return keep


@dataclass
class TopicPreferences:
    """What the user said about topics: boosts {topic_id: weight > 0} and muted topic ids.

    muted   -> papers of these topics are removed before ranking, in every mode.
    boosts  -> score bonus = BOOST_PER_WEIGHT x weight, and each boosted topic is guaranteed some
               candidates (a topic new to the user often has none in the regular candidate pool).
    """

    boosts: dict[int, float] = field(default_factory=dict)
    muted: set[int] = field(default_factory=set)

    def keep_mask(self, paper_topics: np.ndarray) -> np.ndarray:
        return ~np.isin(paper_topics, list(self.muted))

    def bonus(self, paper_topics: np.ndarray) -> np.ndarray:
        return np.array([BOOST_PER_WEIGHT * self.boosts.get(int(t), 0.0) for t in paper_topics], dtype=np.float64)


class TrendProvider(Protocol):
    def topic_trend(self, topic_ids: np.ndarray) -> np.ndarray:
        """One trend score per topic id (0 = flat); NO_TOPIC must give 0."""


class ZeroTrendProvider:
    """Stub until publication years arrive from OpenAlex: every topic is flat."""

    def topic_trend(self, topic_ids: np.ndarray) -> np.ndarray:
        return np.zeros(len(topic_ids), dtype=np.float64)


class HybridLike(Protocol):
    weights: np.ndarray

    def candidate_table(self, user_id: int, candidate_mask: np.ndarray | None = None) -> CandidateTable: ...

    def seen_items(self, user_id: int) -> np.ndarray: ...

    def candidate_table_for_library(self, library: np.ndarray, candidate_mask: np.ndarray | None = None) -> CandidateTable: ...


# --------------------------------------------------------------------------- #
# Building blocks (pure functions, unit-tested)
# --------------------------------------------------------------------------- #
def mmr_select(
    relevance: np.ndarray,
    vectors: np.ndarray,
    k: int,
    lam: float,
    topics: np.ndarray | None = None,
    topic_cap: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy Maximal Marginal Relevance. Returns (picked indices in order, their MMR values).

    relevance is min-max scaled to [0, 1] so that it is comparable to cosine similarity.
    With a topic cap, a candidate whose topic already has `topic_cap` picks is skipped; if the cap
    makes it impossible to reach k, the remaining slots are filled without the cap.
    """
    n = len(relevance)
    k = min(k, n)
    span = relevance.max() - relevance.min() if n else 0
    rel = (relevance - relevance.min()) / span if span > 0 else np.ones(n)
    max_similarity = np.zeros(n)
    available = np.ones(n, dtype=bool)
    picked, values = [], []
    topic_counts: dict[int, int] = {}

    def allowed() -> np.ndarray:
        mask = available.copy()
        if topics is not None and topic_cap is not None:
            full = [t for t, c in topic_counts.items() if c >= topic_cap and t != NO_TOPIC]
            mask &= ~np.isin(topics, full)
        return mask

    while len(picked) < k:
        mask = allowed()
        if not mask.any():           # the cap blocks everything left: relax it
            mask = available.copy()
        mmr = lam * rel - (1 - lam) * max_similarity
        mmr[~mask] = -np.inf
        best = int(np.argmax(mmr))
        picked.append(best)
        values.append(float(mmr[best]))
        available[best] = False
        max_similarity = np.maximum(max_similarity, vectors @ vectors[best])
        if topics is not None:
            topic_counts[int(topics[best])] = topic_counts.get(int(topics[best]), 0) + 1
    return np.array(picked, dtype=np.int64), np.array(values)


def user_topic_profile(
    library: np.ndarray, topics: TopicAssignment, n_top: int = DEFAULT_TOP_TOPICS
) -> tuple[list[int], set[int]]:
    """The user's n most frequent topics in their library, and the parents of those topics."""
    library_topics = topics.topic_of(library)
    library_topics = library_topics[library_topics != NO_TOPIC]
    if len(library_topics) == 0:
        return [], set()
    values, counts = np.unique(library_topics, return_counts=True)
    order = np.lexsort((values, -counts))           # most frequent first, ties by lower id
    top = [int(t) for t in values[order][:n_top]]
    parents = {int(p) for p in topics.parent_of_topics(top) if p != NO_TOPIC}
    return top, parents


def discovery_select(
    candidate_topics: np.ndarray,
    relevance: np.ndarray,
    top_topics: list[int],
    parent_of: Callable[[np.ndarray], np.ndarray],
    user_parents: set[int],
    k: int,
) -> tuple[np.ndarray, list[str]]:
    """Indices of sibling-topic candidates by relevance, then interest fill. Returns (indices, reasons)."""
    known = candidate_topics != NO_TOPIC
    outside_top = ~np.isin(candidate_topics, top_topics)
    parents = parent_of(candidate_topics) if len(candidate_topics) else np.array([], dtype=np.int64)
    same_parent = np.isin(parents, list(user_parents))
    sibling = np.flatnonzero(known & outside_top & same_parent)

    picked = sibling[top_k(relevance[sibling], k)] if len(sibling) else np.array([], dtype=np.int64)
    reasons = ["discovery"] * len(picked)
    if len(picked) < k:                              # too few siblings: fill with interest results
        rest = np.setdiff1d(np.arange(len(relevance)), picked)
        fill = rest[top_k(relevance[rest], k - len(picked))] if len(rest) else np.array([], dtype=np.int64)
        picked = np.concatenate([picked, fill])
        reasons += ["fill"] * len(fill)
    return picked.astype(np.int64), reasons


# --------------------------------------------------------------------------- #
# Cold-start text scoring
# --------------------------------------------------------------------------- #
class TextScorer:
    """Scores every paper against free text: TF-IDF cosine, and SPECTER2 cosine if an encoder is given.

    encode_text(text) -> L2-normalised (768,) vector. It is injected so that the API can load
    SPECTER2 once, and tests can pass a fake encoder.
    """

    def __init__(self, vectorizer, tfidf_matrix, encode_text: Callable[[str], np.ndarray] | None = None):
        self.vectorizer = vectorizer
        self.tfidf_matrix_t = tfidf_matrix.T.tocsr()
        self.encode_text = encode_text

    def tfidf_scores(self, text: str) -> np.ndarray:
        query = self.vectorizer.transform([text])          # already L2-normalised
        return (query @ self.tfidf_matrix_t).toarray().ravel()

    def text_vector(self, text: str) -> np.ndarray | None:
        return self.encode_text(text) if self.encode_text else None


# --------------------------------------------------------------------------- #
# The re-ranker
# --------------------------------------------------------------------------- #
class Reranker:
    """recommend(user_id | ColdStartProfile, k, mode, explore_lambda, trend_beta, filters) -> list[RecItem]."""

    def __init__(
        self,
        hybrid: HybridLike,
        topics: TopicAssignment,
        embeddings: np.ndarray,
        popularity: np.ndarray,
        text_scorer: TextScorer | None = None,
        metadata: pd.DataFrame | None = None,
        trend_provider: TrendProvider | None = None,
        pool_size: int = DEFAULT_POOL_SIZE,
        topic_cap: int = DEFAULT_TOPIC_CAP,
        n_top_topics: int = DEFAULT_TOP_TOPICS,
        similarity_vectors: np.ndarray | None = None,
    ) -> None:
        """similarity_vectors: vectors for the MMR penalty; default = mean-centred embeddings."""
        self.hybrid = hybrid
        self.similarity_vectors = similarity_vectors if similarity_vectors is not None else center_embeddings(embeddings)
        self.topics = topics
        self.embeddings = embeddings
        self.popularity = popularity
        self.text_scorer = text_scorer
        self.metadata = metadata
        self.trend_provider = trend_provider or ZeroTrendProvider()
        self.pool_size = pool_size
        self.topic_cap = topic_cap
        self.n_top_topics = n_top_topics

    def recommend(
        self,
        target: int | ColdStartProfile,
        k: int = 10,
        mode: str = "interest",
        explore_lambda: float = 0.7,
        trend_beta: float = 0.0,
        filters: Filters | None = None,
        candidate_mask: np.ndarray | None = None,
        library: np.ndarray | None = None,
        preferences: TopicPreferences | None = None,
    ) -> list[RecItem]:
        """The single public entry point used by the pipeline and by the API.

        library: explicit paper_ids of the user's library (portal users, or dataset users with
        portal saves). When given, it replaces the train library of `target` everywhere.
        preferences: muted topics (excluded in every mode) and boosted topics (score bonus).
        """
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        preferences = preferences or TopicPreferences()
        if preferences.muted:
            not_muted = preferences.keep_mask(self.topics.paper_topic)
            candidate_mask = not_muted if candidate_mask is None else candidate_mask & not_muted
        if isinstance(target, ColdStartProfile) or mode == "cold_start":
            if not isinstance(target, ColdStartProfile):
                raise ValueError("cold_start mode needs a ColdStartProfile (topics and/or text)")
            return self._cold_start(target, k, filters, candidate_mask)

        user_id = int(target)
        table = self.candidates(user_id, candidate_mask, library, preferences)
        paper_ids = table.paper_ids
        components = table.components(self.hybrid.weights)
        keep = (filters or Filters()).keep_mask(paper_ids, self.metadata)
        paper_ids, components = paper_ids[keep], components[keep]
        candidate_topics = self.topics.topic_of(paper_ids)
        bonus = preferences.bonus(candidate_topics)
        relevance = components.sum(axis=1) + bonus

        reasons = [""] * len(paper_ids)
        if mode == "interest":
            order = top_k(relevance, k)
            final = relevance[order]
        elif mode == "trend":
            final_all = relevance + trend_beta * self.trend_provider.topic_trend(candidate_topics)
            order = top_k(final_all, k)
            final = final_all[order]
        elif mode == "diversity":
            pool = top_k(relevance, self.pool_size)
            picked, values = mmr_select(relevance[pool], self.similarity_vectors[paper_ids[pool]], k, explore_lambda,
                                        candidate_topics[pool], self.topic_cap)
            order, final = pool[picked], values
        else:  # discovery
            if library is None:
                library = self.hybrid.seen_items(user_id)
            top_topics, user_parents = user_topic_profile(library, self.topics, self.n_top_topics)
            order, reason_list = discovery_select(candidate_topics, relevance, top_topics,
                                                  self.topics.parent_of_topics, user_parents, k)
            final = relevance[order]
            reasons = [""] * len(paper_ids)
            for index, reason in zip(order, reason_list):
                reasons[index] = reason

        return [
            RecItem(
                paper_id=int(paper_ids[i]),
                final_score=float(score),
                components={key: float(v) for key, v in zip(COMPONENT_KEYS, components[i])}
                | ({BOOST_KEY: float(bonus[i])} if preferences.boosts else {}),
                topic_id=int(candidate_topics[i]),
                mode=mode,
                reason=reasons[i],
            )
            for i, score in zip(order, final)
        ]

    def candidates(self, user_id: int, candidate_mask: np.ndarray | None, library: np.ndarray | None,
                   preferences: TopicPreferences) -> CandidateTable:
        """The hybrid's candidate table, plus a few papers from each boosted topic."""
        options = {}
        if preferences.boosts:
            options["extra_groups"] = [self.topics.paper_topic == topic for topic in preferences.boosts]
        if library is None:
            return self.hybrid.candidate_table(user_id, candidate_mask, **options)
        return self.hybrid.candidate_table_for_library(library, candidate_mask, **options)

    # ----------------------------------------------------------------- cold start
    def _cold_start(self, profile: ColdStartProfile, k: int, filters, candidate_mask) -> list[RecItem]:
        """Profile from text (TF-IDF + SPECTER2) and chosen topics' centroids; popularity fallback."""
        n_papers = len(self.embeddings)
        w_tfidf, w_sem = self.hybrid.weights[0], self.hybrid.weights[1]
        text = profile.text.strip()

        tfidf = self.text_scorer.tfidf_scores(text) if (text and self.text_scorer) else None
        semantic_vectors = []
        if text and self.text_scorer:
            vector = self.text_scorer.text_vector(text)
            if vector is not None:
                semantic_vectors.append(vector)
        centroids = self.topics.centroids(self.embeddings)
        semantic_vectors += [centroids[t] for t in profile.topic_ids if t in centroids]
        semantic = (self.embeddings @ np.array(semantic_vectors).T).max(axis=1) if semantic_vectors else None

        eligible = np.ones(n_papers, dtype=bool) if candidate_mask is None else candidate_mask.copy()
        eligible &= (filters or Filters()).keep_mask(np.arange(n_papers), self.metadata)

        parts = {key: np.zeros(n_papers) for key in COMPONENT_KEYS}
        if tfidf is None and semantic is None:       # fallback: popular within the chosen topics
            in_topics = np.isin(self.topics.paper_topic, profile.topic_ids) if profile.topic_ids else eligible
            scores = np.where(eligible & in_topics, self.popularity.astype(np.float64), -np.inf)
            order = top_k(scores, k)
            return [RecItem(int(p), float(scores[p]), {key: 0.0 for key in COMPONENT_KEYS},
                            int(self.topics.paper_topic[p]), "cold_start", "popular_in_topics") for p in order]

        # Renormalise the content weights over the signals we actually have.
        signals = {"tfidf": (tfidf, w_tfidf), "specter2": (semantic, w_sem)}
        active = {key: (values, weight) for key, (values, weight) in signals.items() if values is not None}
        weight_sum = sum(weight for _, weight in active.values())
        for key, (values, weight) in active.items():
            share = weight / weight_sum if weight_sum > 0 else 1 / len(active)
            scaled = np.zeros(n_papers)
            low, high = values[eligible].min(), values[eligible].max()
            if high > low:
                scaled = (values - low) / (high - low)
            parts[key] = share * scaled
        total = sum(parts.values())
        total = np.where(eligible, total, -np.inf)
        order = top_k(total, k)
        return [
            RecItem(int(p), float(total[p]), {key: float(parts[key][p]) for key in COMPONENT_KEYS},
                    int(self.topics.paper_topic[p]), "cold_start", "profile")
            for p in order
        ]
