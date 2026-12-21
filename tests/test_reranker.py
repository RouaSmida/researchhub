"""Unit tests for the hybrid helpers and the re-ranker modes, on tiny hand-made data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from engine.hybrid import COMPONENT_KEYS, CandidateTable, min_max, tune_weights, weight_grid
from engine.reranker import (
    ColdStartProfile, Filters, Reranker, TextScorer, discovery_select, mmr_select, user_topic_profile,
)
from engine.topics import NO_TOPIC, TopicAssignment


def unit(rows) -> np.ndarray:
    rows = np.asarray(rows, dtype=float)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


# Six papers. Topics 0 and 1 share parent 0; topic 2 has parent 1. Paper 5 has no topic.
TOPICS = TopicAssignment(
    source="test",
    paper_topic=np.array([0, 0, 1, 2, 0, NO_TOPIC]),
    topic_parent={0: 0, 1: 0, 2: 1},
    topic_names={0: "graphs", 1: "networks", 2: "genes"},
    parent_names={0: "computing", 1: "biology"},
)
EMBEDDINGS = unit([[1, 0], [0.99, 0.1], [0, 1], [-1, 0.1], [0.98, -0.2], [0.5, 0.5]])


class FakeHybrid:
    """Candidates 1..5 for user 0, whose library is paper 0."""

    weights = np.array([0.5, 0.5, 0.0, 0.0])

    def __init__(self, normalized: np.ndarray | None = None):
        self.paper_ids = np.array([1, 2, 3, 4, 5])
        self.normalized = normalized if normalized is not None else np.array(
            [[1.0, 1.0, 0, 0], [0.8, 0.8, 0, 0], [0.6, 0.6, 0, 0], [0.9, 0.9, 0, 0], [0.1, 0.1, 0, 0]]
        )

    def candidate_table(self, user_id, candidate_mask=None):
        return CandidateTable(self.paper_ids, self.normalized)

    def seen_items(self, user_id):
        return np.array([0])


def make_reranker(**kwargs) -> Reranker:
    popularity = np.array([5, 1, 9, 3, 7, 2])
    return Reranker(FakeHybrid(), TOPICS, EMBEDDINGS, popularity, similarity_vectors=EMBEDDINGS, **kwargs)


# ------------------------------------------------------------------ hybrid
def test_min_max_sets_missing_scores_to_zero():
    values = np.array([2.0, 4.0, 3.0, 100.0])
    available = np.array([True, True, True, False])
    assert min_max(values, available).tolist() == [0.0, 1.0, 0.5, 0.0]


def test_weight_grid_has_286_vectors_summing_to_one():
    grid = weight_grid(0.1)
    assert grid.shape == (286, 4)
    assert np.allclose(grid.sum(axis=1), 1) and (grid >= 0).all()


def test_tune_weights_finds_the_informative_strategy():
    # Only the 'als' column ranks the relevant paper (id 30) first.
    table = CandidateTable(np.array([10, 20, 30]), np.array([[1, 1, 1, 0], [0.5, 0.5, 0.5, 0.2], [0, 0, 0, 1.0]]))
    best, results = tune_weights([table], [{30}], k=1)
    assert best["als"] == 1.0 and results[0]["NDCG@1"] == 1.0


# -------------------------------------------------------------------- MMR
def test_mmr_with_lambda_one_is_pure_relevance():
    relevance = np.array([0.9, 0.5, 0.7])
    picked, _ = mmr_select(relevance, EMBEDDINGS[:3], k=3, lam=1.0)
    assert picked.tolist() == [0, 2, 1]


def test_mmr_trades_relevance_for_novelty():
    # Papers 0 and 1 are near-duplicates; paper 2 is orthogonal and a bit less relevant.
    relevance = np.array([1.0, 0.95, 0.8])
    assert mmr_select(relevance, EMBEDDINGS[:3], k=2, lam=1.0)[0].tolist() == [0, 1]
    assert mmr_select(relevance, EMBEDDINGS[:3], k=2, lam=0.5)[0].tolist() == [0, 2]


def test_topic_cap_limits_papers_per_topic_and_relaxes_when_needed():
    relevance = np.array([1.0, 0.9, 0.8, 0.7, 0.2, 0.1])
    topics = np.array([7, 7, 7, 7, 8, 9])
    picked, _ = mmr_select(relevance, unit(np.eye(6)), k=5, lam=1.0, topics=topics, topic_cap=3)
    assert (topics[picked] == 7).sum() == 3 and len(picked) == 5
    same_topic = np.array([7, 7, 7, 7, 7, 7])
    picked, _ = mmr_select(relevance, unit(np.eye(6)), k=5, lam=1.0, topics=same_topic, topic_cap=3)
    assert len(picked) == 5  # cap impossible to respect: filled anyway


# ---------------------------------------------------------------- discovery
def test_user_topic_profile():
    top, parents = user_topic_profile(np.array([0, 1, 2, 5]), TOPICS, n_top=1)
    assert top == [0] and parents == {0}


def test_discovery_picks_sibling_topics_then_fills_with_interest():
    candidate_topics = np.array([0, 1, 2, 0])          # only index 1 is a sibling (topic 1, parent 0)
    relevance = np.array([0.9, 0.3, 0.8, 0.7])
    picked, reasons = discovery_select(candidate_topics, relevance, [0], TOPICS.parent_of_topics, {0}, k=3)
    assert picked.tolist() == [1, 0, 2]
    assert reasons == ["discovery", "fill", "fill"]


def test_discovery_mode_end_to_end():
    items = make_reranker().recommend(0, k=2, mode="discovery")
    assert items[0].paper_id == 2 and items[0].reason == "discovery"   # paper 2 = topic 1 = sibling
    assert items[1].reason == "fill"


# -------------------------------------------------------------------- trend
class FakeTrend:
    def topic_trend(self, topic_ids):
        return np.where(np.asarray(topic_ids) == 2, 1.0, 0.0)  # only topic 2 is growing


def test_trend_mode_boosts_growing_topics():
    reranker = make_reranker(trend_provider=FakeTrend())
    interest = [item.paper_id for item in reranker.recommend(0, k=5, mode="interest")]
    flat = [item.paper_id for item in reranker.recommend(0, k=5, mode="trend", trend_beta=0.0)]
    boosted = [item.paper_id for item in reranker.recommend(0, k=5, mode="trend", trend_beta=1.0)]
    assert flat == interest
    assert boosted[0] == 3 and interest[0] == 1   # paper 3 (topic 2) jumps to the top


def test_default_trend_provider_is_a_no_op():
    reranker = make_reranker()
    assert [i.paper_id for i in reranker.recommend(0, mode="trend", trend_beta=5.0)] == \
           [i.paper_id for i in reranker.recommend(0, mode="interest")]


# ------------------------------------------------------------------- filters
def test_filters_are_no_ops_without_metadata_and_keep_unknown_values():
    ids = np.array([1, 2, 3])
    assert Filters(year_min=2000, exclude_retracted=True).keep_mask(ids, None).all()
    metadata = pd.DataFrame({"publication_year": [1990, None, 2005], "is_retracted": [False, None, True]},
                            index=[1, 2, 3])
    keep = Filters(year_min=2000, exclude_retracted=True).keep_mask(ids, metadata)
    assert keep.tolist() == [False, True, False]   # paper 2 has no metadata: kept


def test_components_add_up_to_the_interest_score():
    for item in make_reranker().recommend(0, k=3, mode="interest"):
        assert sum(item.components.values()) == pytest.approx(item.final_score)
        assert set(item.components) == set(COMPONENT_KEYS)


# ---------------------------------------------------------------- cold start
CORPUS = ["graph algorithms", "graph networks", "gene networks", "gene expression", "graph theory", "misc"]


def make_text_scorer(encode=None) -> TextScorer:
    vectorizer = TfidfVectorizer().fit(CORPUS)
    return TextScorer(vectorizer, vectorizer.transform(CORPUS), encode)


def test_cold_start_from_topics_only_ranks_that_topic_first():
    items = make_reranker().recommend(ColdStartProfile(topic_ids=[2]), k=1)
    assert items[0].paper_id == 3 and items[0].mode == "cold_start"


def test_cold_start_from_text_uses_tfidf_and_the_encoder():
    def encode(text):
        return unit([[0, 1]])[0]           # a fake SPECTER2 pointing at paper 2

    items = make_reranker(text_scorer=make_text_scorer(encode)).recommend(ColdStartProfile(text="gene networks"), k=1)
    assert items[0].paper_id == 2
    assert items[0].components["tfidf"] > 0 and items[0].components["specter2"] > 0


def test_cold_start_without_signal_falls_back_to_popular_in_topics():
    reranker = make_reranker()                        # no text scorer, so the text cannot be used
    items = reranker.recommend(ColdStartProfile(topic_ids=[], text="anything"), k=2)
    assert [i.paper_id for i in items] == [2, 4] and items[0].reason == "popular_in_topics"


def test_cold_start_mode_requires_a_profile():
    with pytest.raises(ValueError):
        make_reranker().recommend(0, mode="cold_start")


# ------------------------------------------------------------------ centring
def test_center_embeddings_removes_the_common_direction():
    from engine.content_semantic import center_embeddings

    rng = np.random.default_rng(0)
    vectors = unit(rng.normal(size=(200, 8)) + 5.0)      # every vector shares a big common offset
    assert (vectors @ vectors.T).mean() > 0.9            # anisotropic, like raw SPECTER2
    centered = center_embeddings(vectors)
    assert np.allclose(np.linalg.norm(centered, axis=1), 1, atol=1e-5)
    assert abs((centered @ centered.T)[~np.eye(200, dtype=bool)].mean()) < 0.05
