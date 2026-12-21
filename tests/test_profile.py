"""Interest profile, Bubble Meter, topic boosts/mutes and the similar_researchers_topic rule (toy data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from engine.explainer import Explainer
from engine.hybrid import CandidateTable
from engine.profile import bubble_meter, bubble_scores, interest_clusters, top_keywords, topic_distribution
from engine.reranker import BOOST_KEY, BOOST_PER_WEIGHT, ColdStartProfile, RecItem, Reranker, TopicPreferences
from engine.topics import NO_TOPIC, TopicAssignment

# 8 papers, 4 topics, 2 parents (topics 0-1 -> parent 0, topics 2-3 -> parent 1); paper 7 has no topic.
TOPICS = TopicAssignment("test", np.array([0, 0, 1, 1, 2, 2, 3, NO_TOPIC]), {0: 0, 1: 0, 2: 1, 3: 1},
                         {0: "graphs", 1: "nets", 2: "proteins", 3: "genes"}, {0: "computing", 1: "biology"})
VECTORS = np.eye(8)
TERMS = np.array(["graph", "net", "protein"])
TFIDF = sparse.csr_matrix(np.array([[1, 0, 0], [.8, .6, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 0]]))


def rows(*libraries) -> sparse.csr_matrix:
    matrix = np.zeros((len(libraries), 8))
    for row, library in enumerate(libraries):
        matrix[row, list(library)] = 1
    return sparse.csr_matrix(matrix)


# ------------------------------------------------------------------ Bubble Meter
def test_bubble_score_extremes_and_coverage():
    result = bubble_scores(rows([0, 1, 2], [0, 4], [0, 1, 2, 4], [7]), TOPICS)
    assert result["total"] == 2
    assert result["score"][0] == pytest.approx(1.0)            # one parent group only
    assert result["score"][1] == pytest.approx(0.0)            # evenly spread
    share = np.array([0.75, 0.25])
    assert result["score"][2] == pytest.approx(1 + (share * np.log(share)).sum() / np.log(2))
    assert np.isnan(result["score"][3])                        # no paper with a known topic
    assert result["covered"].tolist() == [1, 2, 2, 0]


def test_bubble_meter_message_percentile_and_empty_library():
    meter = bubble_meter(np.array([0, 4]), TOPICS, population=np.array([0.0, 0.5, 1.0, np.nan]))
    assert meter["groups_covered"] == 2 and meter["percentile"] == pytest.approx(33.3)
    assert bubble_meter(np.array([], dtype=np.int64), TOPICS)["bubble_score"] is None


# ------------------------------------------------------------------ profile
def test_keywords_topics_and_clusters():
    library = np.array([0, 1, 4])
    keywords = top_keywords(library, TFIDF, TERMS)
    assert keywords[0]["keyword"] == "graph" and keywords[0]["n_papers"] == 2
    distribution = topic_distribution(np.array([0, 1, 4, 7]), TOPICS)
    assert [row["name"] for row in distribution] == ["graphs", "proteins"]
    assert distribution[0]["share"] == pytest.approx(2 / 3, abs=1e-3)
    clusters = interest_clusters(library, VECTORS, TFIDF, TERMS)
    assert len(clusters) == 1 and clusters[0]["size"] == 3
    assert set(clusters[0]["representative_paper_ids"]) == {0, 1, 4}


# ------------------------------------------------------------------ boosts and mutes
class FakeHybrid:
    """Candidates 1-6 with falling scores; honours the mask and the extra groups like the real one."""

    weights = np.array([1.0, 0.0, 0.0, 0.0])
    scores = {1: 1.0, 2: 0.8, 3: 0.6, 4: 0.4}

    def seen_items(self, user_id):
        return np.array([0])

    def candidate_table(self, user_id, candidate_mask=None, extra_groups=None):
        ids = [p for p in self.scores if candidate_mask is None or candidate_mask[p]]
        for group in extra_groups or []:
            ids += [p for p in np.flatnonzero(group) if p not in ids and (candidate_mask is None or candidate_mask[p])]
        first = np.array([self.scores.get(p, 0.0) for p in ids])
        return CandidateTable(np.array(ids, dtype=np.int64), np.column_stack([first] + [np.zeros(len(ids))] * 3))


def reranker() -> Reranker:
    return Reranker(FakeHybrid(), TOPICS, VECTORS, np.arange(8.0), similarity_vectors=VECTORS)


@pytest.mark.parametrize("mode", ["interest", "diversity", "discovery", "trend"])
def test_muted_topic_never_appears(mode):
    items = reranker().recommend(0, k=8, mode=mode, preferences=TopicPreferences(muted={1}))
    assert items and all(item.topic_id != 1 for item in items)


def test_muted_topic_never_appears_in_cold_start():
    for profile in (ColdStartProfile(), ColdStartProfile(topic_ids=[0])):
        items = reranker().recommend(profile, k=8, mode="cold_start", preferences=TopicPreferences(muted={2}))
        assert items and all(item.topic_id != 2 for item in items)


def test_boost_adds_a_bonus_that_is_visible_in_the_components():
    preferences = TopicPreferences(boosts={2: 5.0})
    items = reranker().recommend(0, k=4, preferences=preferences)
    assert items[0].paper_id == 4                              # 0.4 + 5 x 0.2 beats 1.0
    assert items[0].components[BOOST_KEY] == pytest.approx(5 * BOOST_PER_WEIGHT)
    assert all(sum(i.components.values()) == pytest.approx(i.final_score) for i in items)


def test_boosting_a_topic_without_candidates_brings_it_in():
    assert 6 not in [i.paper_id for i in reranker().recommend(0, k=8)]
    items = reranker().recommend(0, k=8, preferences=TopicPreferences(boosts={3: 5.0}))
    assert 6 in [i.paper_id for i in items]


def test_no_preferences_changes_nothing():
    plain, empty = reranker().recommend(0, k=4), reranker().recommend(0, k=4, preferences=TopicPreferences())
    assert plain == empty and BOOST_KEY not in plain[0].components


# ------------------------------------------------------------------ similar_researchers_topic
def explainer(train: sparse.csr_matrix) -> Explainer:
    return Explainer([f"paper {i}" for i in range(8)], TFIDF, TERMS, VECTORS, train,
                     pd.DataFrame({"paper_a": [], "paper_b": []}), TOPICS, similarity_vectors=VECTORS)


def fired(train, paper_id, user_id=0, library=None) -> dict:
    item = RecItem(paper_id, 0.5, {}, int(TOPICS.paper_topic[paper_id]), "interest")
    explanation = explainer(train).explain(user_id, item, library=library)
    return {rule.rule_id: rule for rule in explanation.rules}


def test_similar_researchers_rule_uses_only_real_neighbours():
    train = rows([0, 1], [0, 2, 3], [5, 6])                    # user 2 shares nothing with user 0
    rule = fired(train, paper_id=2)["similar_researchers_topic"]
    assert rule.evidence["neighbours"] == 1 and rule.evidence["neighbours_reading_topic"] == 1
    assert "nets" in rule.sentence and "similar reading histories" in rule.sentence
    assert "similar_researchers_topic" not in fired(train, paper_id=4)     # read by a stranger only
    assert "similar_researchers_topic" not in fired(train, paper_id=7)     # paper without a topic


def test_similar_researchers_rule_for_portal_libraries():
    train = rows([0, 1], [0, 2, 3], [5, 6])
    assert "similar_researchers_topic" in fired(train, 5, user_id=-1, library=np.array([6]))
    assert "similar_researchers_topic" not in fired(train, 5, user_id=-1, library=np.array([], dtype=np.int64))


def test_nearest_users_is_cosine_and_excludes_self():
    train = rows([0, 1], [0, 1], [0, 1, 2, 3, 4])
    assert explainer(train).nearest_users(0, np.array([0, 1])).tolist() == [1, 2]
