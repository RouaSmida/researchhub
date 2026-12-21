"""EngineService: the whole recommendation engine, loaded ONCE at API start and kept in memory.

Every route that needs a model goes through this one object, so no request ever trains or
encodes anything: it only scores vectors that are already in RAM (milliseconds).

What is loaded (all files written offline by pipeline/):
- TF-IDF vectoriser + paper matrix, SPECTER2 embeddings + FAISS index, item-KNN neighbours,
  ALS factors, hybrid weights, the topic assignment (k-means now, OpenAlex via config), the
  frozen TRAIN split (dataset users' libraries) and the citation links (for explanations).

How a user is scored (see library_for() in services/library.py for how the library is built):
- dataset user whose library is unchanged  -> the exact per-user path that was evaluated offline;
- any user with a different library        -> the library path: TF-IDF / SPECTER2 / item-KNN
  profiles from the library, ALS by fold-in (implicit's recalculate_user), no retraining;
- empty library                             -> cold_start mode from the chosen topics
  (MostPopular inside those topics if there is nothing else to go on).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

import faiss
import numpy as np
import pandas as pd

from engine.baselines import MostPopularRecommender
from engine.cf_als import AlsRecommender
from engine.cf_itemknn import ItemKnnRecommender
from engine.compare import compare_strategies
from engine.content_semantic import EMBEDDINGS_PATH, Specter2Recommender, center_embeddings
from engine.content_tfidf import TfidfRecommender
from engine.data import ARTIFACTS_DIR, PROCESSED_DIR, REPORTS_DIR, load_papers, load_split
from engine.explainer import Explainer, Explanation
from engine.hybrid import COMPONENT_KEYS, CandidateTable, HybridRecommender
from engine.reranker import MODES, ColdStartProfile, Filters, RecItem, Reranker
from engine.topics import NO_TOPIC, load_topic_assignment

logger = logging.getLogger("researchhub.engine")

STRATEGIES = ("hybrid", "tfidf", "specter2", "itemknn", "als")
STRATEGY_LABELS = {"tfidf": "TF-IDF", "specter2": "SPECTER2", "itemknn": "ItemKNN", "als": "ALS", "hybrid": "Hybrid"}


class WeightedView:
    """The fitted hybrid seen with other weights: a one-hot vector turns it into one strategy.

    The candidate pool (union of the 4 generators' top-200) contains each generator's own top
    list, so one-hot weights rank exactly like that generator alone, and every mode still works.
    """

    def __init__(self, hybrid: HybridRecommender, weights: np.ndarray) -> None:
        self.hybrid = hybrid
        self.weights = weights

    def candidate_table(self, user_id: int, candidate_mask=None) -> CandidateTable:
        return self.hybrid.candidate_table(user_id, candidate_mask)

    def candidate_table_for_library(self, library, candidate_mask=None) -> CandidateTable:
        return self.hybrid.candidate_table_for_library(library, candidate_mask)

    def seen_items(self, user_id: int) -> np.ndarray:
        return self.hybrid.seen_items(user_id)


@dataclass
class UserContext:
    """Everything the engine needs to know about one portal user for one request."""

    dataset_user_id: int | None          # CiteULike-a index for demo accounts, else None
    library: np.ndarray                  # paper_ids (train + portal saves - removals)
    library_is_train: bool               # True -> use the evaluated per-user path
    excluded: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))  # downvoted
    interest_topic_ids: list[int] = field(default_factory=list)

    @property
    def engine_user(self) -> int:
        return self.dataset_user_id if self.dataset_user_id is not None else -1


class EngineService:
    """Loads every artifact once; recommend / explain / compare / similar for the routes."""

    def __init__(self) -> None:
        started = time.perf_counter()
        self.papers = load_papers()
        self.titles: list[str] = self.papers["title"].tolist()
        self.n_papers = len(self.papers)
        train = load_split("train")
        self.embeddings = np.load(EMBEDDINGS_PATH)
        self.similarity_vectors = center_embeddings(self.embeddings)   # computed once, shared
        self.faiss_index = faiss.read_index(str(ARTIFACTS_DIR / "specter2.faiss"))
        self.topics = load_topic_assignment()

        self.generators = {
            "tfidf": TfidfRecommender.load(ARTIFACTS_DIR, train),
            "specter2": Specter2Recommender(self.embeddings).fit(train),   # profiles built lazily
            "itemknn": ItemKnnRecommender.load(ARTIFACTS_DIR / "itemknn_topk.npz", train),
            "als": AlsRecommender.load(ARTIFACTS_DIR / "als_model.npz", train),
        }
        weights_file = json.loads((ARTIFACTS_DIR / "hybrid_weights.json").read_text())
        self.hybrid = HybridRecommender(self.generators, weights_file["weights"]).fit(train)
        self.popularity = MostPopularRecommender().fit(train).popularity

        self.rerankers = {"hybrid": self._reranker(self.hybrid)}
        for index, key in enumerate(COMPONENT_KEYS):
            one_hot = np.zeros(len(COMPONENT_KEYS))
            one_hot[index] = 1.0
            self.rerankers[key] = self._reranker(WeightedView(self.hybrid, one_hot))

        tfidf = self.generators["tfidf"]
        self.explainer = Explainer(
            self.titles, tfidf.paper_vectors, tfidf.vectorizer.get_feature_names_out(), self.embeddings,
            self.hybrid.train_matrix, pd.read_parquet(PROCESSED_DIR / "citations.parquet"), self.topics,
            similarity_vectors=self.similarity_vectors,
        )
        self.topic_sizes = pd.Series(self.topics.paper_topic).value_counts().to_dict()
        self.load_seconds = time.perf_counter() - started
        logger.info("engine loaded in %.1f s (topics: %s, weights %s)", self.load_seconds, self.topics.source,
                    self.hybrid.weights_dict())

    def _reranker(self, hybrid_like) -> Reranker:
        return Reranker(hybrid_like, self.topics, self.embeddings, self.popularity,
                        similarity_vectors=self.similarity_vectors)

    # ------------------------------------------------------------------ helpers
    def candidate_mask(self, user: UserContext) -> np.ndarray:
        """All papers except the ones the user downvoted (excluded immediately)."""
        mask = np.ones(self.n_papers, dtype=bool)
        mask[user.excluded] = False
        return mask

    def _library_argument(self, user: UserContext) -> np.ndarray | None:
        """None -> the evaluated per-user path; an array -> the library path."""
        return None if user.library_is_train else user.library

    def topic_info(self, topic_id: int) -> dict | None:
        if topic_id == NO_TOPIC:
            return None
        parent = int(self.topics.parent_of_topics([topic_id])[0])
        return {"id": int(topic_id), "name": self.topics.topic_name(topic_id), "parent_id": parent,
                "parent_name": self.topics.parent_names.get(parent, f"field {parent}")}

    # ---------------------------------------------------------- recommendations
    def recommend(self, user: UserContext, k: int = 10, strategy: str = "hybrid", mode: str = "interest",
                  explore_lambda: float = 0.7, trend_beta: float = 0.0,
                  filters: Filters | None = None) -> tuple[list[RecItem], str]:
        """Top-k RecItems and the mode actually used (cold_start when the library is empty)."""
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        reranker = self.rerankers[strategy]
        mask = self.candidate_mask(user)
        mask[user.library] = False
        if len(user.library) == 0 or mode == "cold_start":
            profile = ColdStartProfile(topic_ids=user.interest_topic_ids)
            return reranker.recommend(profile, k, "cold_start", filters=filters, candidate_mask=mask), "cold_start"
        target = user.engine_user
        items = reranker.recommend(target, k, mode, explore_lambda=explore_lambda, trend_beta=trend_beta,
                                   filters=filters, candidate_mask=mask, library=self._library_argument(user))
        return items, mode

    def explain(self, user: UserContext, item: RecItem) -> Explanation:
        library = None if user.library_is_train and user.dataset_user_id is not None else user.library
        return self.explainer.explain(user.engine_user, item, library=library,
                                      interest_topic_ids=user.interest_topic_ids)

    def explain_paper(self, user: UserContext, paper_id: int, strategy: str = "hybrid",
                      mode: str = "interest") -> tuple[Explanation, bool]:
        """Full explanation of one paper for this user, recommended or not.

        Returns (explanation, in_candidates): components come from the user's candidate table;
        a paper outside it has all components 0 (none of the generators ranked it in its top-200).
        """
        weights = self.rerankers[strategy].hybrid.weights
        in_candidates = False
        components = {key: 0.0 for key in COMPONENT_KEYS}
        if len(user.library):
            library = self._library_argument(user)
            table = (self.hybrid.candidate_table(user.engine_user) if library is None
                     else self.hybrid.candidate_table_for_library(library))
            row = np.flatnonzero(table.paper_ids == paper_id)
            if len(row):
                in_candidates = True
                components = {key: float(v) for key, v in zip(COMPONENT_KEYS, table.components(weights)[row[0]])}
        item = RecItem(paper_id, sum(components.values()), components, int(self.topics.paper_topic[paper_id]),
                       "cold_start" if len(user.library) == 0 else mode)
        return self.explain(user, item), in_candidates

    def compare(self, user: UserContext, k: int = 10) -> dict:
        """The 4 single strategies and the hybrid side by side, with pairwise Jaccard overlap."""
        strategies = {STRATEGY_LABELS[key]: model for key, model in self.generators.items()}
        strategies["Hybrid"] = self.hybrid
        mask = self.candidate_mask(user)
        if len(user.library) == 0:
            return {"user_id": None, "k": k, "lists": {}, "overlap": [], "paper_in_n_lists": {},
                    "note": "empty library: strategies need at least one saved paper"}
        library = self._library_argument(user)
        return compare_strategies(user.engine_user, strategies, k=k, candidate_mask=mask, library=library)

    # ------------------------------------------------------------------ papers
    def similar(self, paper_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Nearest papers by SPECTER2 cosine (FAISS inner-product index on unit vectors)."""
        scores, ids = self.faiss_index.search(self.embeddings[paper_id: paper_id + 1], k + 1)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != paper_id][:k]

    def offline_metrics(self) -> dict:
        return json.loads((REPORTS_DIR / "metrics_val.json").read_text())
