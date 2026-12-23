"""Rule-based explainer: the 4-step explanation pipeline (no LLM).

1. Generate recommendations    -> done by the re-ranker (RecItem).
2. Extract common characteristics between the paper and the user's TRAIN library:
   shared TF-IDF keywords, most similar library paper, co-savers, citation links, topic.
3. Apply predefined rules, each turning one piece of evidence into a sentence:
     keywords      top TF-IDF terms of the paper shared with >= 2 library papers
     similar_paper highest SPECTER2 cosine with a library paper, on mean-centred vectors, if >= 0.60
                   (raw SPECTER2 cosines are >= 0.80 for 66% of ALL pairs, so 0.80 on raw vectors
                   would fire for unrelated papers; centred, a paper's nearest neighbour is ~0.70)
     community     the paper is an item-KNN neighbour of the library; N = real train users who
                   saved it AND at least one paper of this library
     citation      a citation link with a library paper: "Cited by your paper" / "Cites your paper"
                   when OpenAlex referenced_works gives the direction, else "Linked by citation"
                   (CiteULike-a's own links are undirected)
     discovery     picked by discovery mode from a sibling topic
     interest      cold start: the paper's topic is one the user chose (or popular inside it);
                   otherwise: the paper's topic is one the user boosted, and the boost raised its score
     similar_researchers_topic
                   the paper's topic is among the top 5 topics of the user's 50 nearest researchers
                   (cosine between libraries in TRAIN; each neighbour counts equally)
     same_author   an author of the paper (OpenAlex author id) wrote papers of the library:
                   "By <author>, whom you have read N times" (the most read author)
     trending      the paper's subfield is emerging (engine/trends.py):
                   "Its subfield <name> grew X% over <first>-<last year of the window>"
     venue         the paper appeared in a top-tier venue (A* conference or Q1 journal, engine/venues.py):
                   "Published in an A* conference (CORE ICORE2026)". An external signal about the venue,
                   not the paper; lower ranks and unranked venues add nothing.
4. Return a structured Explanation: rules fired (id, sentence, evidence data) and the weighted
   components of the hybrid score (the contribution bar), ready for display.
Every sentence is built only from evidence computed here, so an explanation cannot be invented.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from engine.content_semantic import center_embeddings
from engine.reranker import BOOST_KEY, RecItem, TrendProvider, user_topic_profile
from engine.topics import NO_TOPIC, TopicAssignment
from engine.venues import TIER, rank_label

N_PAPER_TERMS = 15          # look at the paper's 15 strongest TF-IDF terms
MIN_LIBRARY_PAPERS_PER_KEYWORD = 2
MAX_KEYWORDS_SHOWN = 3
SIMILAR_PAPER_THRESHOLD = 0.60  # on mean-centred SPECTER2 vectors
N_NEAREST_USERS = 50        # similar_researchers_topic: neighbourhood size
N_NEIGHBOUR_TOPICS = 5      # ... and how many of the neighbours' topics count as "frequently explored"
# The rule that looks at the same kind of evidence as each single strategy (used by the XAI Lab).
# ALS works with hidden factors, which no sentence can name: the topics read by the nearest
# researchers are the closest readable evidence, not a trace of the ALS computation.
STRATEGY_RULES = {"tfidf": "keywords", "specter2": "similar_paper", "itemknn": "community",
                  "als": "similar_researchers_topic"}


@dataclass
class RuleHit:
    rule_id: str
    sentence: str
    evidence: dict


@dataclass
class Explanation:
    paper_id: int
    mode: str
    final_score: float
    components: dict[str, float]
    rules: list[RuleHit] = field(default_factory=list)

    def sentences(self) -> list[str]:
        return [rule.sentence for rule in self.rules]


def short_title(title: str, limit: int = 80) -> str:
    return title if len(title) <= limit else title[: limit - 1].rstrip() + "…"


def user_topic_shares(train_matrix: sparse.csr_matrix, topics: TopicAssignment) -> tuple[np.ndarray, np.ndarray]:
    """(sorted topic ids, matrix users x topics): the share of each user's library in each topic."""
    topic_ids = np.array(sorted(topics.topic_parent), dtype=np.int64)
    membership = (topics.paper_topic[:, None] == topic_ids[None, :]).astype(np.float32)   # papers x topics
    counts = np.asarray(train_matrix @ membership)
    sizes = np.asarray(train_matrix.sum(axis=1)).reshape(-1, 1)
    return topic_ids, counts / np.maximum(sizes, 1)


class Explainer:
    """Builds an Explanation for (user, RecItem) from train-only evidence."""

    def __init__(
        self,
        titles: list[str],
        tfidf_matrix: sparse.csr_matrix,
        terms: np.ndarray,
        embeddings: np.ndarray,
        train_matrix: sparse.csr_matrix,
        citations: pd.DataFrame,
        topics: TopicAssignment,
        metadata: pd.DataFrame | None = None,
        trend_provider: TrendProvider | None = None,
        similarity_vectors: np.ndarray | None = None,
        similar_threshold: float = SIMILAR_PAPER_THRESHOLD,
        directed: pd.DataFrame | None = None,
    ) -> None:
        """similarity_vectors: vectors for the similar_paper rule; default = mean-centred embeddings.

        metadata: engine/metadata.load_metadata() (author_ids, author_names) for same_author.
        trend_provider: engine/trends.TrendScores for the trending rule.
        directed: (citing_id, cited_id) pairs from OpenAlex; they add the direction to citation links
        and add the OpenAlex links that CiteULike-a does not have.
        """
        self.titles = titles
        self.similarity_vectors = similarity_vectors if similarity_vectors is not None else center_embeddings(embeddings)
        self.similar_threshold = similar_threshold
        self.tfidf = tfidf_matrix.tocsr()
        self.terms = terms
        self.embeddings = embeddings
        self.train_matrix = train_matrix.tocsr()
        self.train_matrix_csc = train_matrix.tocsc()  # fast "who saved paper j"
        self.topics = topics
        self.metadata = metadata
        self.trend_provider = trend_provider
        self.user_sizes = np.asarray(self.train_matrix.sum(axis=1)).ravel()
        self.topic_ids, self.user_topic_share = user_topic_shares(self.train_matrix, topics)
        self.citation_neighbors: dict[int, set[int]] = {}
        for a, b in zip(citations["paper_a"], citations["paper_b"]):
            self.citation_neighbors.setdefault(int(a), set()).add(int(b))
            self.citation_neighbors.setdefault(int(b), set()).add(int(a))
        self.cites: set[tuple[int, int]] = set()      # (citing, cited)
        if directed is not None:
            for citing, cited in zip(directed["citing_id"], directed["cited_id"]):
                self.cites.add((int(citing), int(cited)))
                self.citation_neighbors.setdefault(int(citing), set()).add(int(cited))
                self.citation_neighbors.setdefault(int(cited), set()).add(int(citing))
        self.paper_authors: dict[int, list[tuple[str, str]]] = {}   # paper_id -> [(author id, name)]
        if metadata is not None and "author_ids" in metadata:
            for paper_id, ids, names in zip(metadata.index, metadata["author_ids"], metadata["author_names"]):
                if ids is not None and len(ids):
                    self.paper_authors[int(paper_id)] = [(str(i), str(n)) for i, n in zip(ids, names) if i]

    # ------------------------------------------------------------------ public
    def explain(self, user_id: int, item: RecItem, library: np.ndarray | None = None,
                interest_topic_ids: list[int] | None = None,
                statement_terms: list[int] | None = None) -> Explanation:
        """Fire every rule for one recommended item.

        library: explicit library for portal users (default: the user's train papers). user_id is
        only used to leave the user out of the co-saver count; -1 for users outside the dataset.
        interest_topic_ids: the topics a user chose at onboarding (used by the cold-start rule).
        statement_terms: TF-IDF columns of the user's research sentence (used by the cold-start rule).
        """
        if library is None:
            library = self.train_matrix[user_id].indices
        library = np.asarray(library, dtype=np.int64)
        library = library[library != item.paper_id]   # a saved paper is no evidence for itself
        explanation = Explanation(item.paper_id, item.mode, item.final_score, dict(item.components))
        rules = [
            self.rule_keywords(item.paper_id, library),
            self.rule_similar_paper(item.paper_id, library),
            self.rule_community(user_id, item, library),
            self.rule_citation(item.paper_id, library),
            self.rule_discovery(item, library),
            self.rule_interest(item, interest_topic_ids or []),
            self.rule_statement(item, statement_terms or []),
            self.rule_similar_researchers_topic(user_id, item, library),
            self.rule_same_author(item.paper_id, library),
            self.rule_trending(item),
            self.rule_venue(item.paper_id),
        ]
        explanation.rules = [rule for rule in rules if rule is not None]
        return explanation

    # ------------------------------------------------------------------- rules
    def rule_keywords(self, paper_id: int, library: np.ndarray) -> RuleHit | None:
        """Top TF-IDF terms of the paper that also occur in >= 2 library papers."""
        row = self.tfidf[paper_id]
        if row.nnz == 0 or len(library) == 0:
            return None
        strongest = row.indices[np.argsort(-row.data)[:N_PAPER_TERMS]]
        library_terms = self.tfidf[library][:, strongest]            # (n_library, n_terms)
        papers_per_term = np.asarray((library_terms > 0).sum(axis=0)).ravel()
        shared = [(term, count) for term, count in zip(strongest, papers_per_term)
                  if count >= MIN_LIBRARY_PAPERS_PER_KEYWORD][:MAX_KEYWORDS_SHOWN]
        if not shared:
            return None
        shown = [term for term, _ in shared]
        column_index = [list(strongest).index(term) for term in shown]
        n_papers = int((library_terms[:, column_index] > 0).sum(axis=1).astype(bool).sum())
        words = [str(self.terms[term]) for term in shown]
        noun = "keyword" if len(words) == 1 else "keywords"
        sentence = f"Shares the {noun} {', '.join(words)} with {n_papers} papers in your library"
        return RuleHit("keywords", sentence, {"keywords": words, "n_library_papers": n_papers})

    def rule_similar_paper(self, paper_id: int, library: np.ndarray) -> RuleHit | None:
        """The closest library paper by (centred) SPECTER2 cosine, if above the threshold."""
        if len(library) == 0:
            return None
        similarities = self.similarity_vectors[library] @ self.similarity_vectors[paper_id]
        best = int(np.argmax(similarities))
        similarity = float(similarities[best])
        if similarity < self.similar_threshold:
            return None
        library_paper = int(library[best])
        sentence = f"Very close to “{short_title(self.titles[library_paper])}” (similarity {similarity:.2f})"
        return RuleHit("similar_paper", sentence, {"library_paper_id": library_paper, "similarity": round(similarity, 3)})

    def rule_community(self, user_id: int, item: RecItem, library: np.ndarray) -> RuleHit | None:
        """Counts real train users who saved this paper and at least one paper of this library."""
        if item.components.get("itemknn", 0.0) <= 0 or len(library) == 0:
            return None
        savers = self.train_matrix_csc[:, item.paper_id].indices
        savers = savers[savers != user_id]
        if len(savers) == 0:
            return None
        overlap = np.asarray(self.train_matrix[savers][:, library].sum(axis=1)).ravel()
        co_savers = int((overlap > 0).sum())
        if co_savers == 0:
            return None
        noun = "researcher" if co_savers == 1 else "researchers"
        sentence = f"{co_savers} {noun} with libraries like yours saved it"
        return RuleHit("community", sentence, {"n_co_savers": co_savers, "n_savers": int(len(savers))})

    def direction(self, paper_id: int, other: int) -> str:
        """'cites' (paper_id cites other), 'cited_by' (other cites paper_id), 'both' or 'unknown'."""
        forward, backward = (paper_id, other) in self.cites, (other, paper_id) in self.cites
        if forward and backward:
            return "both"
        return "cites" if forward else "cited_by" if backward else "unknown"

    def rule_citation(self, paper_id: int, library: np.ndarray) -> RuleHit | None:
        """A citation link with a library paper; directed links are named first."""
        linked = sorted(self.citation_neighbors.get(paper_id, set()) & set(library.tolist()))
        if not linked:
            return None
        directions = {other: self.direction(paper_id, other) for other in linked}
        linked.sort(key=lambda other: (directions[other] == "unknown", other))   # directed first
        first, direction = linked[0], directions[linked[0]]
        title = short_title(self.titles[first])
        if direction in ("cited_by", "both"):
            sentence = f"Cited by your paper “{title}”"
        elif direction == "cites":
            sentence = f"Cites your paper “{title}”"
        else:
            sentence = f"Linked by citation to “{title}”"
        if len(linked) > 1:
            sentence += f" and linked to {len(linked) - 1} more of your papers"
        return RuleHit("citation", sentence, {"library_paper_ids": linked,
                                              "directions": {str(o): directions[o] for o in linked}})

    def cited_with(self, paper_id: int) -> list[int]:
        """Papers linked to this one by a citation (CiteULike-a or OpenAlex), in either direction."""
        return sorted(self.citation_neighbors.get(paper_id, set()))

    def rule_discovery(self, item: RecItem, library: np.ndarray) -> RuleHit | None:
        """Fires for discovery picks: a sibling topic of one of the user's top topics."""
        if item.mode != "discovery" or item.reason != "discovery" or item.topic_id == NO_TOPIC:
            return None
        top_topics, _ = user_topic_profile(library, self.topics)
        parent = self.topics.parent_of_topics([item.topic_id])[0]
        close = [t for t in top_topics if self.topics.parent_of_topics([t])[0] == parent]
        if not close:
            return None
        familiar = self.topics.topic_name(close[0])
        sentence = f"Outside your usual topics, but close to {familiar}"
        return RuleHit("discovery", sentence, {"paper_topic": item.topic_id, "user_topic": close[0], "parent": int(parent)})

    def rule_interest(self, item: RecItem, interest_topic_ids: list[int]) -> RuleHit | None:
        """Cold start: the paper's topic is one the user chose. Other modes: a boost raised its score."""
        if item.components.get(BOOST_KEY, 0.0) > 0:
            topic = self.topics.topic_name(item.topic_id)
            return RuleHit("interest", f"In {topic}, a topic you boosted",
                           {"topic_id": item.topic_id, "reason": "boosted", "bonus": round(item.components[BOOST_KEY], 3)})
        if item.mode != "cold_start" or item.topic_id == NO_TOPIC or item.topic_id not in interest_topic_ids:
            return None
        topic = self.topics.topic_name(item.topic_id)
        if item.reason == "popular_in_topics":
            sentence = f"Among the most saved papers in {topic}, a topic you chose"
        else:
            sentence = f"Matches {topic}, a topic you chose"
        return RuleHit("interest", sentence, {"topic_id": item.topic_id, "reason": item.reason})

    def rule_statement(self, item: RecItem, statement_terms: list[int]) -> RuleHit | None:
        """Cold start: words of the user's own research sentence that the paper really contains.

        Same rule id as rule_interest: both say "because of what you told us you work on".
        """
        if item.mode != "cold_start" or not statement_terms:
            return None
        weights = self.tfidf[item.paper_id, statement_terms].toarray().ravel()
        shared: list[str] = []
        for i in np.argsort(-weights, kind="stable"):
            term = str(self.terms[statement_terms[i]])
            already_said = set(" ".join(shared).split())
            if weights[i] > 0 and not set(term.split()) <= already_said:   # "gene networks" covers "gene"
                shared.append(term)
        shared = shared[:MAX_KEYWORDS_SHOWN]
        if not shared:
            return None
        return RuleHit("interest", f"Mentions {', '.join(shared)} from your research description",
                       {"reason": "description", "keywords": shared})

    def nearest_users(self, user_id: int, library: np.ndarray) -> np.ndarray:
        """The N_NEAREST_USERS train users most similar to this library.

        cosine(u, v) = |library_u & library_v| / sqrt(|library_u| x |library_v|) on the binary matrix.
        Users with nothing in common are never neighbours; user_id itself is left out.
        """
        overlap = np.asarray(self.train_matrix_csc[:, library].sum(axis=1)).ravel()
        cosine = overlap / np.sqrt(np.maximum(self.user_sizes, 1) * max(len(library), 1))
        if user_id >= 0:
            cosine[user_id] = 0.0
        order = np.argsort(-cosine, kind="stable")[:N_NEAREST_USERS]
        return order[cosine[order] > 0]

    def neighbour_top_topics(self, user_id: int, library: np.ndarray) -> tuple[dict[int, float], np.ndarray]:
        """({topic_id: mean share of the neighbours' libraries} for the top topics, the neighbours)."""
        neighbours = self.nearest_users(user_id, library)
        if len(neighbours) == 0:
            return {}, neighbours
        shares = self.user_topic_share[neighbours].mean(axis=0)
        top = [i for i in np.argsort(-shares, kind="stable")[:N_NEIGHBOUR_TOPICS] if shares[i] > 0]
        return {int(self.topic_ids[i]): float(shares[i]) for i in top}, neighbours

    def rule_similar_researchers_topic(self, user_id: int, item: RecItem, library: np.ndarray) -> RuleHit | None:
        """The paper's topic is one of the topics the user's nearest researchers read most."""
        if item.topic_id == NO_TOPIC or len(library) == 0:
            return None
        top_topics, neighbours = self.neighbour_top_topics(user_id, library)
        if item.topic_id not in top_topics:
            return None
        column = int(np.searchsorted(self.topic_ids, item.topic_id))
        n_reading = int((self.user_topic_share[neighbours, column] > 0).sum())
        sentence = (f"Addresses “{self.topics.topic_name(item.topic_id)}”, a topic frequently explored by "
                    f"researchers with similar reading histories")
        return RuleHit("similar_researchers_topic", sentence, {
            "topic_id": item.topic_id, "rank_among_neighbour_topics": list(top_topics).index(item.topic_id) + 1,
            "neighbours": int(len(neighbours)), "neighbours_reading_topic": n_reading,
            "mean_library_share": round(top_topics[item.topic_id], 3)})

    def rule_venue(self, paper_id: int) -> RuleHit | None:
        """Top-tier venue only (A* or Q1): the line is meant to inform, not to rank every paper."""
        if self.metadata is None or "venue_rank" not in self.metadata:
            return None
        rank = self.metadata.at[paper_id, "venue_rank"]
        if not isinstance(rank, str) or TIER.get(rank) != 1:
            return None
        source = self.metadata.at[paper_id, "venue_rank_source"]
        venue = self.metadata.at[paper_id, "venue"]
        sentence = f"Published in {rank_label(rank)} ({source})"
        return RuleHit("venue", sentence, {"venue_rank": rank, "source": source,
                                           "venue": venue if isinstance(venue, str) else None})

    def rule_same_author(self, paper_id: int, library: np.ndarray) -> RuleHit | None:
        """An author of the paper who also wrote library papers (matched on OpenAlex author ids)."""
        authors = self.paper_authors.get(int(paper_id))
        if not authors:
            return None
        names = dict(authors)
        counts: dict[str, int] = {}
        for library_paper in library.tolist():
            for author_id, _ in self.paper_authors.get(library_paper, ()):
                if author_id in names:
                    counts[author_id] = counts.get(author_id, 0) + 1
        if not counts:
            return None
        order = [author_id for author_id, _ in authors]   # ties: the earlier author of the paper
        author_id = max(counts, key=lambda a: (counts[a], -order.index(a)))
        times = counts[author_id]
        noun = "time" if times == 1 else "times"
        return RuleHit("same_author", f"By {names[author_id]}, whom you have read {times} {noun}",
                       {"author": names[author_id], "author_id": author_id, "n_library_papers": times})

    def rule_trending(self, item: RecItem) -> RuleHit | None:
        """The paper's subfield is emerging: name it with its growth over the scoring window."""
        if self.trend_provider is None or item.topic_id == NO_TOPIC or not hasattr(self.trend_provider, "emerging_info"):
            return None
        info = self.trend_provider.emerging_info(item.topic_id)
        if info is None:
            return None
        first, last = info["years"]
        name = self.topics.topic_name(item.topic_id)
        if info["growth"] is not None:
            sentence = f"Its subfield {name} grew {info['growth']:.0%} over {first}–{last}"
        else:
            sentence = f"Its subfield {name} is among the fastest growing over {first}–{last}"
        return RuleHit("trending", sentence, {"topic_id": item.topic_id, "growth": info["growth"], "years": [first, last],
                                              "trend_score": float(self.trend_provider.topic_trend([item.topic_id])[0])})
