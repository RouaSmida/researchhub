"""The safety rule of the assignment through the HTTP API: no recommended paper is in the library.

200 random demo users x every strategy x every mode. Half of the users first save three papers the
API recommends to them and remove one of their own, so train AND portal libraries are covered;
they also save one edition of a confirmed duplicate pair. The forbidden set is the library, the
removed papers and their confirmed twins (engine/duplicates.py).
Split in 4 independent shards, which can run in parallel processes once the test database is ready
(TEST_DATABASE_READY=1, see backend/README.md).
"""

from __future__ import annotations

import numpy as np
import pytest

API = "/api/v1"
N_USERS, N_SHARDS, SEED = 200, 4, 42
STRATEGIES = ("hybrid", "tfidf", "specter2", "itemknn", "als")
MODES = ("interest", "diversity", "discovery", "trend", "cold_start")


@pytest.fixture
def no_rate_limit():
    """25 calls per user in a row: the limiter is tested elsewhere, so it is switched off here."""
    from backend.app.core.limiter import limiter
    limiter.enabled = False
    yield
    limiter.enabled = True


def headers_for(user_id: int) -> dict:
    """An access token for a demo user, without 200 deliberately slow bcrypt logins."""
    from backend.app.core.security import create_token
    from backend.app.db.models import User
    return {"Authorization": f"Bearer {create_token(User(id=user_id, role='researcher'), 'access')}"}


@pytest.mark.parametrize("shard", range(N_SHARDS), ids=lambda s: f"shard{s}")
def test_api_never_recommends_a_library_paper(client, no_rate_limit, shard):
    from engine.duplicates import load_twins
    twins = load_twins()
    users = np.random.default_rng(SEED).choice(5_551, N_USERS, replace=False)[shard::N_SHARDS].tolist()
    violations = []
    for position, user_id in enumerate(users):
        headers = headers_for(user_id)
        removed = set()
        if position % 2:
            for item in client.get(f"{API}/recommendations?k=3", headers=headers).json()["items"]:
                assert client.post(f"{API}/library/{item['paper']['id']}", headers=headers).status_code == 201
            twin_edition = int(twins.pairs[position % len(twins.pairs), 0])
            client.post(f"{API}/library/{twin_edition}", headers=headers)       # 201, or 409 if already saved
            first = client.get(f"{API}/library", headers=headers).json()["papers"][0]["paper"]["id"]
            assert client.delete(f"{API}/library/{first}", headers=headers).status_code == 200
            removed = {first}
        library = {entry["paper"]["id"] for entry in client.get(f"{API}/library", headers=headers).json()["papers"]}
        forbidden = set(twins.expand(np.array(sorted(library | removed), dtype=np.int64)).tolist())
        for strategy in STRATEGIES:
            for mode in MODES:
                response = client.get(f"{API}/recommendations?strategy={strategy}&mode={mode}", headers=headers)
                assert response.status_code == 200, response.text
                papers = {item["paper"]["id"] for item in response.json()["items"]}
                if len(papers) != 10 or papers & forbidden:
                    violations.append((user_id, strategy, mode, len(papers), sorted(papers & forbidden)))
    assert not violations, f"{len(violations)} violations, first: {violations[:5]}"
