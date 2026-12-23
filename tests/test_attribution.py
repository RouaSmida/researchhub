"""Token attribution helpers (engine/attribution.py, backend/app/services/attribution.py), without the model."""

import subprocess
import sys

import numpy as np

from backend.app.services.attribution import closest_library_paper, utf16_offset
from engine.attribution import Attribution, WordScore, is_content_word, remove_words


def word(text, segment, start, score):
    return WordScore(text, segment, start, start + len(text), score)


def test_content_words_skip_punctuation_and_stop_words():
    assert is_content_word("recommender") and is_content_word("2004")
    assert not is_content_word("the") and not is_content_word(",") and not is_content_word("-")


def test_top_keeps_positive_scores_in_order():
    result = Attribution(1, 2, 0.8, 0.1, 0.0, [word("a1", "abstract", 0, 0.1), word("b2", "abstract", 3, -0.5),
                                                  word("c3", "title", 0, 0.4)])
    assert [w.text for w in result.top(5)] == ["c3", "a1"]


def test_remove_words_deletes_the_given_occurrences_only():
    title = "Evaluating recommender systems"
    abstract = "Recommender systems help users. Users like recommender ideas."
    removed = [word("recommender", "title", 11, 1.0), word("Users", "abstract", 32, 0.5)]
    new_title, new_abstract = remove_words(title, abstract, removed)
    assert new_title == "Evaluating systems"
    assert new_abstract == "Recommender systems help users. like recommender ideas."


def test_utf16_offsets_for_javascript():
    text = "naïve 𝛼-model"            # the math alpha takes two UTF-16 code units
    start = text.index("model")
    assert utf16_offset(text, start) == start + 1


class FakeEngine:
    def __init__(self):
        vectors = np.array([[1, 0], [0.9, 0.436], [0, 1], [0.6, 0.8]], dtype=np.float32)
        self.similarity_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_closest_library_paper_excludes_the_paper_itself():
    engine = FakeEngine()
    assert closest_library_paper(engine, np.array([0, 1, 2]), 0)[0] == 1
    assert closest_library_paper(engine, np.array([0]), 0) is None


def test_api_import_loads_neither_torch_nor_captum():
    """The model is imported inside the attribution call only: the recommendation path never pays for it."""
    code = ("import sys, backend.app.main; "
            "print('torch' in sys.modules, 'captum' in sys.modules)")
    # Dummy settings so that the import works on a clean machine without .env (as in the CI).
    env = {"DATABASE_URL": "postgresql+psycopg://x/x", "JWT_SECRET": "test-only-not-a-secret", "PATH": ""}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert result.stdout.split()[-2:] == ["False", "False"]
