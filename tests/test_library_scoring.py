"""The library path (portal users) must give the same scores as the per-user path on the same papers.

Toy data at real shapes: N_PAPERS random texts/vectors and a few users with small libraries.
ALS fold-in is checked for closeness (it re-solves the user vector instead of reusing it).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine.cf_als import AlsRecommender
from engine.cf_itemknn import ItemKnnRecommender
from engine.content_semantic import Specter2Recommender
from engine.content_tfidf import TfidfRecommender
from engine.data import N_PAPERS
from engine.hybrid import HybridRecommender

RNG = np.random.default_rng(0)
WORDS = [f"word{i}" for i in range(300)]
TEXTS = [" ".join(RNG.choice(WORDS, 12)) for _ in range(N_PAPERS)]
EMBEDDINGS = RNG.normal(size=(N_PAPERS, 16)).astype(np.float32)
EMBEDDINGS /= np.linalg.norm(EMBEDDINGS, axis=1, keepdims=True)
# 40 users, each saving 20-40 papers from the first 400 (so CF has overlap to learn from).
TRAIN = pd.DataFrame(
    [(user, int(paper)) for user in range(40) for paper in RNG.choice(400, RNG.integers(20, 40), replace=False)],
    columns=["user_id", "paper_id"],
)


@pytest.fixture(scope="module")
def generators():
    return {
        "tfidf": TfidfRecommender(TEXTS).fit(TRAIN),
        "specter2": Specter2Recommender(EMBEDDINGS).fit(TRAIN),
        "itemknn": ItemKnnRecommender(n_neighbors=20).fit(TRAIN),
        "als": AlsRecommender(factors=8, iterations=10, alpha=40.0).fit(TRAIN),
    }


@pytest.mark.parametrize("key", ["tfidf", "specter2", "itemknn"])
def test_library_scores_equal_user_scores(generators, key):
    model = generators[key]
    for user in (0, 7, 31):
        library = model.seen_items(user)
        np.testing.assert_allclose(model.score_library(library), model.score(user), rtol=1e-5, atol=1e-6)


def test_als_fold_in_is_close_to_trained_user(generators):
    als = generators["als"]
    for user in (0, 7, 31):
        folded = als.score_library(als.seen_items(user))
        trained = als.score(user)
        assert np.corrcoef(folded, trained)[0, 1] > 0.95


def test_als_fold_in_works_after_load(generators, tmp_path):
    path = tmp_path / "als.npz"
    generators["als"].save(path)
    loaded = AlsRecommender.load(path, TRAIN)
    library = np.array([1, 2, 3, 50])
    np.testing.assert_allclose(loaded.score_library(library), generators["als"].score_library(library), rtol=1e-4, atol=1e-5)


def test_tfidf_and_itemknn_load_match_fit(generators, tmp_path):
    generators["tfidf"].save(tmp_path)
    generators["itemknn"].save(tmp_path / "knn.npz")
    tfidf = TfidfRecommender.load(tmp_path, TRAIN)
    knn = ItemKnnRecommender.load(tmp_path / "knn.npz", TRAIN)
    np.testing.assert_allclose(tfidf.score(5), generators["tfidf"].score(5), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(knn.score(5), generators["itemknn"].score(5), rtol=1e-5, atol=1e-6)


def test_hybrid_library_table_for_new_user(generators):
    hybrid = HybridRecommender(generators).fit(TRAIN)
    library = np.array([3, 10, 200])                      # a brand-new user who saved 3 papers
    table = hybrid.candidate_table_for_library(library)
    assert len(table.paper_ids) > 0
    assert not set(library) & set(table.paper_ids.tolist())  # saved papers are never recommended
    assert len(hybrid.recommend_for_library(library, k=10)) == 10
