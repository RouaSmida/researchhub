"""Safety rule of the assignment: "Previously selected papers must not appear in the results."

Real engine, 200 random dataset users, every strategy x every mode, on two libraries per user:
the train library, and the same library changed in the portal (one paper removed, three saved).
Confirmed duplicates count as selected too (engine/duplicates.py): the forbidden set is the library,
the removed papers and their twins, and a last test gives a portal user ONE edition of each confirmed
pair, the case where the content models would otherwise rank the other edition first.
The same rule is checked through the HTTP API in tests/backend/test_never_recommend_library_api.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from engine.data import ARTIFACTS_DIR, SPLITS_DIR
from engine.reranker import MODES

N_USERS, N_SHARDS = 200, 4      # shards can run in parallel: pytest -k shard0, -k shard1, ...
SEED = 42
ARTIFACTS = ("als_model.npz", "hybrid_weights.json", "itemknn_topk.npz", "tfidf_matrix.npz", "specter2.faiss",
             "topics_kmeans.json")
pytestmark = [pytest.mark.needs_artifacts, pytest.mark.skipif(
    not (SPLITS_DIR / "train.parquet").exists() or not all((ARTIFACTS_DIR / name).exists() for name in ARTIFACTS),
    reason="engine artifacts missing: run the pipeline first")]


@pytest.fixture(scope="module")
def engine():
    from backend.app.services.engine import EngineService
    return EngineService()


def sample_users(engine) -> list[int]:
    n_users = engine.hybrid.train_matrix.shape[0]
    return np.random.default_rng(SEED).choice(n_users, N_USERS, replace=False).tolist()


def portal_library(engine, user_id: int, library: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove one library paper and save three papers the system itself recommends (the hardest case)."""
    saved = engine.hybrid.recommend(user_id, 3)
    return np.sort(np.concatenate([library[1:], saved])), library[:1]


@pytest.mark.parametrize("shard", range(N_SHARDS), ids=lambda s: f"shard{s}")
@pytest.mark.parametrize("portal_changes", [False, True], ids=["train_library", "portal_library"])
def test_no_strategy_or_mode_recommends_a_library_paper(engine, portal_changes, shard):
    from backend.app.services.engine import STRATEGIES, UserContext
    users = sample_users(engine)[shard::N_SHARDS]
    checked, violations = 0, []
    for user_id in users:
        library = np.sort(engine.hybrid.seen_items(user_id)).astype(np.int64)
        removed = np.array([], dtype=np.int64)
        if portal_changes:
            library, removed = portal_library(engine, user_id, library)
        user = UserContext(user_id, library, library_is_train=not portal_changes, removed=removed)
        forbidden = set(engine.twins.expand(np.concatenate([library, removed])).tolist())
        for strategy in STRATEGIES:
            for mode in MODES:
                items, _ = engine.recommend(user, 10, strategy, mode)
                checked += 1
                overlap = forbidden & {item.paper_id for item in items}
                if overlap or len(items) != 10 or len({item.paper_id for item in items}) != 10:
                    violations.append((user_id, strategy, mode, len(items), sorted(overlap)))
        compared = engine.compare(user)["lists"]
        violations += [(user_id, name, "compare") for name, papers in compared.items() if forbidden & set(papers)]
    assert len(users) == N_USERS // N_SHARDS and checked == len(users) * len(STRATEGIES) * len(MODES)
    assert not violations, f"{len(violations)} violations, first: {violations[:5]}"


@pytest.mark.parametrize("direction", ["a_saved", "b_saved"])
def test_the_twin_of_a_saved_paper_is_never_recommended(engine, direction):
    """A one-paper portal library per confirmed pair: its other edition must not appear anywhere."""
    from backend.app.services.engine import STRATEGIES, UserContext
    pairs = engine.twins.pairs if direction == "a_saved" else engine.twins.pairs[:, ::-1]
    assert len(pairs) > 0, "no confirmed pairs: run pipeline/flag_duplicates.py"
    violations = []
    for saved, twin in pairs.tolist():
        user = UserContext(None, np.array([saved], dtype=np.int64), library_is_train=False)
        for strategy in STRATEGIES:
            for mode in MODES:
                items, _ = engine.recommend(user, 10, strategy, mode)
                papers = {item.paper_id for item in items}
                if twin in papers or saved in papers:
                    violations.append((saved, twin, strategy, mode))
    assert not violations, f"{len(violations)} violations, first: {violations[:5]}"
