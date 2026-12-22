"""Unit tests for the rule-based explainer, on a tiny hand-made library."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from engine.explainer import Explainer
from engine.reranker import RecItem
from engine.topics import TopicAssignment

TITLES = ["Graph mining", "Graph kernels", "Protein folding", "Graph neural nets", "Cooking"]
TERMS = np.array(["graph", "kernel", "protein", "neural", "food"])
# TF-IDF rows: papers 0, 1 and 3 share "graph"; paper 3 also has "neural", which only it has.
TFIDF = sparse.csr_matrix(np.array([
    [0.9, 0.0, 0.0, 0.0, 0.0],
    [0.7, 0.7, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.6, 0.0, 0.0, 0.8, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0],
]))
EMBEDDINGS = np.array([[1, 0], [0.96, 0.28], [0, 1], [0.9, 0.436], [-1, 0]], dtype=float)
EMBEDDINGS /= np.linalg.norm(EMBEDDINGS, axis=1, keepdims=True)
# Users: 0 owns papers 0 and 1. Users 1 and 2 saved paper 3; only user 1 also saved paper 0.
TRAIN = sparse.csr_matrix(np.array([
    [1, 1, 0, 0, 0],
    [1, 0, 0, 1, 0],
    [0, 0, 1, 1, 0],
], dtype=np.float32))
CITATIONS = pd.DataFrame({"paper_a": [1], "paper_b": [3]})
TOPICS = TopicAssignment("test", np.array([0, 0, 2, 1, 3]), {0: 0, 1: 0, 2: 1, 3: 1},
                         {0: "graph mining", 1: "deep learning", 2: "proteins", 3: "cooking"}, {})


def explainer(**kwargs) -> Explainer:
    # On 5 toy vectors, mean-centring would distort the geometry: use the raw vectors and 0.80 here.
    return Explainer(TITLES, TFIDF, TERMS, EMBEDDINGS, TRAIN, CITATIONS, TOPICS,
                     similarity_vectors=EMBEDDINGS, similar_threshold=0.80, **kwargs)


def item(paper_id=3, mode="interest", reason="", itemknn=0.2) -> RecItem:
    components = {"tfidf": 0.3, "specter2": 0.2, "itemknn": itemknn, "als": 0.1}
    return RecItem(paper_id, sum(components.values()), components, int(TOPICS.paper_topic[paper_id]), mode, reason)


def rules_of(explanation) -> dict:
    return {rule.rule_id: rule for rule in explanation.rules}


def test_keywords_rule_needs_two_library_papers():
    rule = rules_of(explainer().explain(0, item()))["keywords"]
    assert rule.evidence["keywords"] == ["graph"]           # "neural" is in no library paper
    assert rule.sentence == "Shares the keyword graph with 2 papers in your library"


def test_similar_paper_rule_uses_the_threshold():
    rule = rules_of(explainer().explain(0, item(3)))["similar_paper"]
    assert rule.evidence["library_paper_id"] == 1 and rule.evidence["similarity"] >= 0.80
    assert "similar_paper" not in rules_of(explainer().explain(0, item(2)))   # protein paper: far away


def test_community_counts_real_co_savers():
    rule = rules_of(explainer().explain(0, item(3)))["community"]
    assert rule.evidence["n_co_savers"] == 1                # user 1 yes; user 2 shares nothing
    assert rule.sentence == "1 researcher with libraries like yours saved it"
    assert "community" not in rules_of(explainer().explain(0, item(3, itemknn=0.0)))


def test_citation_rule():
    rule = rules_of(explainer().explain(0, item(3)))["citation"]
    assert rule.sentence == "Linked by citation to “Graph kernels”"


def test_discovery_rule_only_for_discovery_picks():
    rules = rules_of(explainer().explain(0, item(3, mode="discovery", reason="discovery")))
    assert rules["discovery"].sentence == "Outside your usual topics, but close to graph mining"
    assert "discovery" not in rules_of(explainer().explain(0, item(3, mode="discovery", reason="fill")))


def test_placeholder_rules_stay_inactive_without_metadata():
    rules = rules_of(explainer().explain(0, item(3)))
    assert "same_author" not in rules and "trending" not in rules


def test_same_author_rule_activates_with_metadata():
    metadata = pd.DataFrame({"author_ids": [["A1"], ["A1", "B2"], [], ["A1"], []],
                             "author_names": [["Ada"], ["Ada", "Bob"], [], ["Ada"], []]})
    rule = rules_of(explainer(metadata=metadata).explain(0, item(3)))["same_author"]
    assert rule.sentence == "By Ada, whom you have read 2 times"
    assert rule.evidence["author_id"] == "A1"


def test_same_author_matches_ids_not_names():
    """Two different people with the same display name are not the same author."""
    metadata = pd.DataFrame({"author_ids": [["A1"], ["A1"], [], ["A9"], []],
                             "author_names": [["Ada"], ["Ada"], [], ["Ada"], []]})
    assert "same_author" not in rules_of(explainer(metadata=metadata).explain(0, item(3)))


def test_citation_rule_names_the_direction_when_known():
    cites = pd.DataFrame({"citing_id": [1], "cited_id": [3]})        # library paper 1 cites paper 3
    rule = rules_of(explainer(directed=cites).explain(0, item(3)))["citation"]
    assert rule.sentence == "Cited by your paper “Graph kernels”"
    cited = pd.DataFrame({"citing_id": [3], "cited_id": [0]})        # paper 3 cites library paper 0
    rule = rules_of(explainer(directed=cited).explain(0, item(3)))["citation"]
    assert rule.sentence.startswith("Cites your paper “Graph mining”")   # directed link named first
    assert rule.evidence["directions"] == {"0": "cites", "1": "unknown"}


class FakeTrends:
    def __init__(self, emerging: dict[int, float | None]):
        self.emerging = emerging

    def topic_trend(self, topic_ids):
        return np.array([0.3 if int(t) in self.emerging else 0.0 for t in np.atleast_1d(topic_ids)])

    def emerging_info(self, topic_id):
        if int(topic_id) not in self.emerging or not self.emerging[int(topic_id)]:
            return None
        return {"growth": self.emerging[int(topic_id)], "years": [2005, 2009]}


def test_trending_rule_fires_only_for_growing_emerging_subfields():
    rule = rules_of(explainer(trend_provider=FakeTrends({1: 0.45})).explain(0, item(3)))["trending"]
    assert rule.sentence == "Its subfield deep learning grew 45% over 2005–2009"
    assert "trending" not in rules_of(explainer(trend_provider=FakeTrends({0: 0.45})).explain(0, item(3)))


def test_components_are_passed_through_for_the_contribution_bar():
    explanation = explainer().explain(0, item(3))
    assert explanation.components == item(3).components


def test_interest_rule_only_for_chosen_topics_in_cold_start():
    chosen = int(TOPICS.paper_topic[3])
    cold = RecItem(3, 0.5, {}, chosen, "cold_start", "profile")
    assert "interest" in rules_of(explainer().explain(-1, cold, library=np.array([], dtype=np.int64),
                                                      interest_topic_ids=[chosen]))
    assert "interest" not in rules_of(explainer().explain(-1, cold, library=np.array([], dtype=np.int64),
                                                          interest_topic_ids=[chosen + 100]))
    warm = RecItem(3, 0.5, {}, chosen, "interest")
    assert "interest" not in rules_of(explainer().explain(0, warm, interest_topic_ids=[chosen]))
