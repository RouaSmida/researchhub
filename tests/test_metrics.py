"""Hand-checked examples for engine/metrics.py and the shared top_k ranking helper."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine import metrics
from engine.base import top_k


def test_accuracy_on_a_hand_computed_list():
    # Ranked list: hits at ranks 2 and 4; the user has 3 relevant papers.
    recommended = np.array([10, 11, 12, 13, 14])
    relevant = {11, 13, 99}
    m = metrics.accuracy_at_k(recommended, relevant, k=5)
    assert m["Precision"] == pytest.approx(2 / 5)
    assert m["Recall"] == pytest.approx(2 / 3)
    assert m["HitRate"] == 1.0
    assert m["MRR"] == pytest.approx(1 / 2)
    assert m["MAP"] == pytest.approx((1 / 2 + 2 / 4) / 3)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert m["NDCG"] == pytest.approx(dcg / idcg)


def test_perfect_and_empty_lists():
    perfect = metrics.accuracy_at_k(np.array([1, 2]), {1, 2}, k=2)
    assert perfect["NDCG"] == pytest.approx(1.0) and perfect["MAP"] == pytest.approx(1.0)
    miss = metrics.accuracy_at_k(np.array([5, 6]), {1}, k=2)
    assert miss["NDCG"] == 0 and miss["MRR"] == 0 and miss["HitRate"] == 0


def test_intra_list_diversity():
    identical = np.array([[1.0, 0.0], [1.0, 0.0]])
    orthogonal = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert metrics.intra_list_diversity(np.array([0, 1]), identical) == pytest.approx(0.0)
    assert metrics.intra_list_diversity(np.array([0, 1]), orthogonal) == pytest.approx(1.0)


def test_top_k_orders_best_first_and_skips_excluded():
    scores = np.array([0.1, 0.9, -np.inf, 0.5, 0.9])
    assert top_k(scores, 3).tolist() == [1, 4, 3]  # tie 0.9 broken by lower paper_id
    assert top_k(scores, 10).tolist() == [1, 4, 3, 0]  # -inf never returned
