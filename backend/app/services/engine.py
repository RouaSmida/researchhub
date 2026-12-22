"""EngineService: the whole recommendation engine, loaded ONCE at API start and kept in memory.

Every route that needs a model goes through this one object, so no request ever trains or
encodes anything: it only scores vectors that are already in RAM (milliseconds).

What is loaded (all files written offline by pipeline/):
- TF-IDF vectoriser + paper matrix, SPECTER2 embeddings + FAISS index, item-KNN neighbours,
  ALS factors, hybrid weights, the topic assignment (OpenAlex subfields by default, k-means via
  RESEARCHHUB_TOPIC_SOURCE), the frozen TRAIN split (dataset users' libraries), the citation links
  (CiteULike-a undirected + OpenAlex directed), the OpenAlex metadata (year / type / retraction
  filters, same_author rule) and the subfield trends (trend mode, trending rule).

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
from engine.base import top_k
from engine.compare import compare_lists
from engine.content_semantic import EMBEDDINGS_PATH, Specter2Recommender, center_embeddings
from engine.content_tfidf import TfidfRecommender
from engine.data import ARTIFACTS_DIR, PROCESSED_DIR, REPORTS_DIR, load_papers, load_split
from engine.duplicates import load_twins
from engine.explainer import Explainer, Explanation
from engine.hybrid import COMPONENT_KEYS, CandidateTable, HybridRecommender
from engine.metadata import load_directed_citations, load_metadata
from engine.profile import bubble_meter, bubble_scores, interest_clusters, top_keywords, topic_distribution
from engine.reranker import (
    BOOST_KEY, MODES, ColdStartProfile, Filters, RecItem, Reranker, TextScorer, TopicPreferences,
    user_topic_profile,
)
from engine.topics import NO_TOPIC, load_topic_assignment
from engine.trends import TRENDS_PATH, load_trend_provider

logger = logging.getLogger("researchhub.engine")

COLD_START_EXPLAIN_DEPTH = 200   # a new user's paper is "a candidate" when it is in their first 200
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

    def candidate_table(self, user_id: int, candidate_mask=None, extra_groups=None) -> CandidateTable:
        return self.hybrid.candidate_table(user_id, candidate_mask, extra_groups)

    def candidate_table_for_library(self, library, candidate_mask=None, extra_groups=None) -> CandidateTable:
        return self.hybrid.candidate_table_for_library(library, candidate_mask, extra_groups)

    def seen_items(self, user_id: int) -> np.ndarray:
        return self.hybrid.seen_items(user_id)


@dataclass
class UserContext:
    """Everything the engine needs to know about one portal user for one request."""

    dataset_user_id: int | None          # CiteULike-a index for demo accounts, else None
    library: np.ndarray                  # paper_ids (train + portal saves - removals)
    library_is_train: bool               # True -> use the evaluated per-user path
    excluded: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))  # downvoted
    removed: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))   # taken out of the library
    votes: dict[int, int] = field(default_factory=dict)                                 # latest vote per paper
    preferences: TopicPreferences = field(default_factory=TopicPreferences)             # boosted / muted topics
    research_statement: str = ""         # the onboarding sentence, used only for cold start

    @property
    def interest_topic_ids(self) -> list[int]:
        """Topics the user added or boosted (the cold-start profile)."""
        return sorted(self.preferences.boosts)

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
        self.metadata = load_metadata()            # None before the OpenAlex enrichment
        # Trend scores are per OpenAlex subfield: with k-means topics there is no trend signal.
        self.trends = load_trend_provider() if self.topics.source == "openalex" else None
        self.trend_payload = json.loads(TRENDS_PATH.read_text()) if self.trends is not None else None

        self.generators = {
            "tfidf": TfidfRecommender.load(ARTIFACTS_DIR, train),
            "specter2": Specter2Recommender(self.embeddings).fit(train),   # profiles built lazily
            "itemknn": ItemKnnRecommender.load(ARTIFACTS_DIR / "itemknn_topk.npz", train),
            "als": AlsRecommender.load(ARTIFACTS_DIR / "als_model.npz", train),
        }
        weights_file = json.loads((ARTIFACTS_DIR / "hybrid_weights.json").read_text())
        self.hybrid = HybridRecommender(self.generators, weights_file["weights"]).fit(train)
        self.popularity = MostPopularRecommender().fit(train).popularity
        # Confirmed duplicates: the twin of a paper the user has is never recommended (engine/duplicates.py).
        self.twins = load_twins()
        for model in (*self.generators.values(), self.hybrid):
            model.twins = self.twins

        # Cold start from a sentence: TF-IDF only, so the API needs neither torch nor the SPECTER2 model.
        self.text_scorer = TextScorer(self.generators["tfidf"].vectorizer, self.generators["tfidf"].paper_vectors)
        self.rerankers = {"hybrid": self._reranker(self.hybrid)}
        for index, key in enumerate(COMPONENT_KEYS):
            one_hot = np.zeros(len(COMPONENT_KEYS))
            one_hot[index] = 1.0
            self.rerankers[key] = self._reranker(WeightedView(self.hybrid, one_hot))

        tfidf = self.generators["tfidf"]
        self.explainer = Explainer(
            self.titles, tfidf.paper_vectors, tfidf.vectorizer.get_feature_names_out(), self.embeddings,
            self.hybrid.train_matrix, pd.read_parquet(PROCESSED_DIR / "citations.parquet"), self.topics,
            metadata=self.metadata, trend_provider=self.trends, similarity_vectors=self.similarity_vectors,
            directed=load_directed_citations(),
        )
        self.bubble_population = bubble_scores(self.hybrid.train_matrix, self.topics)["score"]
        self.topic_sizes = pd.Series(self.topics.paper_topic).value_counts().to_dict()
        self.load_seconds = time.perf_counter() - started
        logger.info("engine loaded in %.1f s (topics: %s, weights %s)", self.load_seconds, self.topics.source,
                    self.hybrid.weights_dict())

    def _reranker(self, hybrid_like) -> Reranker:
        return Reranker(hybrid_like, self.topics, self.embeddings, self.popularity,
                        similarity_vectors=self.similarity_vectors, text_scorer=self.text_scorer,
                        metadata=self.metadata, trend_provider=self.trends)

    # ------------------------------------------------------------------ helpers
    def candidate_mask(self, user: UserContext) -> np.ndarray:
        """All papers except the library, the papers removed from it, the downvoted ones, and their twins."""
        mask = np.ones(self.n_papers, dtype=bool)
        mask[self.twins.expand(np.concatenate([user.library, user.removed, user.excluded]))] = False
        return mask

    def _library_argument(self, user: UserContext) -> np.ndarray | None:
        """None -> the evaluated per-user path; an array -> the library path."""
        return None if user.library_is_train else user.library

    def statement_terms(self, statement: str) -> list[int]:
        """Vocabulary columns of the user's research sentence, strongest TF-IDF weight first."""
        if not statement:
            return []
        row = self.text_scorer.vectorizer.transform([statement]).tocsr()
        return [int(i) for i in row.indices[np.argsort(-row.data, kind="stable")]]

    def cold_start_profile(self, user: UserContext) -> ColdStartProfile:
        """Chosen topics + research sentence. A sentence without any known word would score every paper 0: ignore it."""
        usable_text = user.research_statement if self.statement_terms(user.research_statement) else ""
        return ColdStartProfile(topic_ids=user.interest_topic_ids, text=usable_text)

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
        if len(user.library) == 0 or mode == "cold_start":
            return reranker.recommend(self.cold_start_profile(user), k, "cold_start", filters=filters, candidate_mask=mask,
                                      preferences=user.preferences), "cold_start"
        target = user.engine_user
        items = reranker.recommend(target, k, mode, explore_lambda=explore_lambda, trend_beta=trend_beta,
                                   filters=filters, candidate_mask=mask, library=self._library_argument(user),
                                   preferences=user.preferences)
        return items, mode

    def explain(self, user: UserContext, item: RecItem) -> Explanation:
        library = None if user.library_is_train and user.dataset_user_id is not None else user.library
        return self.explainer.explain(user.engine_user, item, library=library,
                                      interest_topic_ids=user.interest_topic_ids,
                                      statement_terms=self.statement_terms(user.research_statement))

    def explain_paper(self, user: UserContext, paper_id: int, strategy: str = "hybrid",
                      mode: str = "interest") -> tuple[Explanation, bool]:
        """Full explanation of one paper for this user, recommended or not.

        Returns (explanation, in_candidates): components come from the user's candidate table;
        a paper outside it has all components 0 (none of the generators ranked it in its top-200).
        """
        reranker = self.rerankers[strategy]
        topic_id = int(self.topics.paper_topic[paper_id])
        mask = self.candidate_mask(user)
        if len(user.library) == 0:
            ranked = reranker.recommend(self.cold_start_profile(user), COLD_START_EXPLAIN_DEPTH, "cold_start",
                                        candidate_mask=mask, preferences=user.preferences)
            found = next((item for item in ranked if item.paper_id == paper_id), None)
            no_score = RecItem(paper_id, 0.0, {key: 0.0 for key in COMPONENT_KEYS}, topic_id, "cold_start")
            return self.explain(user, found or no_score), found is not None

        in_candidates = False
        components = {key: 0.0 for key in COMPONENT_KEYS}
        mask &= user.preferences.keep_mask(self.topics.paper_topic)
        table = reranker.candidates(user.engine_user, mask, self._library_argument(user), user.preferences)
        row = np.flatnonzero(table.paper_ids == paper_id)
        if len(row):
            in_candidates = True
            components = {key: float(v) for key, v in zip(COMPONENT_KEYS, table.components(reranker.hybrid.weights)[row[0]])}
            if user.preferences.boosts:
                components[BOOST_KEY] = float(user.preferences.bonus(self.topics.paper_topic[[paper_id]])[0])
        reason = ""
        if mode == "discovery" and in_candidates:   # same test as the re-ranker, so the feed and this page agree
            top_topics, _ = user_topic_profile(user.library, self.topics)
            reason = "fill" if topic_id in top_topics else "discovery"
        item = RecItem(paper_id, sum(components.values()), components, topic_id,
                       "interest" if mode == "cold_start" else mode, reason)
        return self.explain(user, item), in_candidates

    def compare(self, user: UserContext, k: int = 10) -> dict:
        """The 4 single strategies and the hybrid side by side, with pairwise Jaccard overlap."""
        if len(user.library) == 0:
            return {"user_id": None, "k": k, "lists": {}, "overlap": [], "paper_in_n_lists": {},
                    "note": "empty library: strategies need at least one saved paper"}
        rankings = self._strategy_rankings(self._plain_candidates(user))
        lists = {STRATEGY_LABELS[key]: [int(p) for p in ranked[:k]] for key, ranked in rankings.items()}
        return {"k": k, **compare_lists(lists)}

    def _plain_candidates(self, user: UserContext) -> CandidateTable:
        """The hybrid's candidates without topic boosts, so that only the strategies differ. Muted topics stay hidden."""
        mask = self.candidate_mask(user) & user.preferences.keep_mask(self.topics.paper_topic)
        library = self._library_argument(user)
        if library is None:
            return self.hybrid.candidate_table(user.engine_user, mask)
        return self.hybrid.candidate_table_for_library(library, mask)

    def _strategy_rankings(self, table: CandidateTable) -> dict[str, np.ndarray]:
        """{strategy: its own top papers, best first}, at most as many as each strategy proposes to the hybrid.

        A paper with score 0 is left out: the strategy found nothing that links it to the library.
        """
        scores = {key: table.normalized[:, column] for column, key in enumerate(COMPONENT_KEYS)}
        scores["hybrid"] = table.hybrid_scores(self.hybrid.weights)
        rankings = {}
        for key, values in scores.items():
            order = top_k(values, self.hybrid.n_candidates)
            rankings[key] = table.paper_ids[order[values[order] > 0]]
        return rankings

    def strategy_ranks(self, user: UserContext, paper_id: int) -> tuple[dict[str, int | None], Explanation]:
        """One paper seen by every strategy: its rank in each (None = not ranked) and the hybrid's explanation."""
        ranks: dict[str, int | None] = {key: None for key in (*COMPONENT_KEYS, "hybrid")}
        components = {key: 0.0 for key in COMPONENT_KEYS}
        if len(user.library):
            table = self._plain_candidates(user)
            for key, ranked in self._strategy_rankings(table).items():
                position = np.flatnonzero(ranked == paper_id)
                ranks[key] = int(position[0]) + 1 if len(position) else None
            row = np.flatnonzero(table.paper_ids == paper_id)
            if len(row):
                parts = table.components(self.hybrid.weights)[row[0]]
                components = {key: float(value) for key, value in zip(COMPONENT_KEYS, parts)}
        topic_id = int(self.topics.paper_topic[paper_id])
        item = RecItem(paper_id, sum(components.values()), components, topic_id, "interest")
        return ranks, self.explain(user, item)

    # ----------------------------------------------------------- interest profile
    def interest_profile(self, user: UserContext) -> dict:
        """Keywords, topics, interest clusters and Bubble Meter of the user's current library."""
        tfidf = self.generators["tfidf"]
        return {
            "library_size": len(user.library),
            "topic_source": self.topics.source,
            "keywords": top_keywords(user.library, tfidf.paper_vectors, self.explainer.terms),
            "topics": topic_distribution(user.library, self.topics),
            "clusters": interest_clusters(user.library, self.embeddings, tfidf.paper_vectors, self.explainer.terms),
            "bubble": bubble_meter(user.library, self.topics, self.bubble_population),
        }

    # ------------------------------------------------------------------ papers
    def similar(self, paper_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Nearest papers by SPECTER2 cosine (FAISS inner-product index on unit vectors)."""
        scores, ids = self.faiss_index.search(self.embeddings[paper_id: paper_id + 1], k + 1)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != paper_id][:k]

    def cited_with(self, paper_id: int) -> list[tuple[int, str]]:
        """Citation-linked papers with the direction seen from paper_id ('cites', 'cited_by', 'both',
        'unknown'), directed links first, then the most saved first."""
        links = [(other, self.explainer.direction(paper_id, other)) for other in self.explainer.cited_with(paper_id)]
        return sorted(links, key=lambda link: (link[1] == "unknown", -self.popularity[link[0]], link[0]))

    def offline_metrics(self) -> dict:
        return json.loads((REPORTS_DIR / "metrics_val.json").read_text())
