"""Token attribution API (with a fake attributor: no torch model) and the venue ranks (badge fields,
"venue rank >= ..." filter on search and recommendations, the venue explanation rule)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete

from engine.attribution import Attribution, WordScore, is_content_word
from engine.venues import TIER, VENUE_RANKS_PATH

API = "/api/v1"
DEMO_USER = 503


class FakeAttributor:
    """Scores the first content words of the abstract 3, 2, 1, like an attribution would."""

    steps = 32
    loaded = True
    load_seconds = 0.0
    memory_mb = 0.0

    def __init__(self):
        self.calls = 0

    def attribute(self, paper_id, title, abstract, library_paper_id, library_vector):
        self.calls += 1
        words, position = [], 0
        for token in abstract.split():
            start = abstract.index(token, position)
            position = start + len(token)
            if is_content_word(token) and token.isalpha() and len(words) < 3:
                words.append(WordScore(token, "abstract", start, position, float(3 - len(words))))
        return Attribution(paper_id, library_paper_id, 0.7, 0.05, 0.001, words, False, 0.01)


@pytest.fixture
def fake_attribution(client):
    from backend.app.db.models import TokenAttribution
    from backend.app.db.session import SessionLocal
    from backend.app.services.attribution import AttributionService

    app = client.app
    previous = getattr(app.state, "attribution_service", None)
    service = AttributionService(app.state.engine)
    service.attributor = FakeAttributor()
    app.state.attribution_service = service
    yield service
    app.state.attribution_service = previous
    with SessionLocal() as db:            # the fake results must not stay in the cache
        db.execute(delete(TokenAttribution))
        db.commit()


def top_recommendation(client, headers) -> int:
    return client.get(f"{API}/recommendations?k=1", headers=headers).json()["items"][0]["paper"]["id"]


def test_attribution_requires_login(client):
    assert client.get(f"{API}/explanations/1/attribution").status_code == 401


def test_attribution_without_library_explains_why_it_is_empty(client, fake_attribution, new_user):
    headers, _, _ = new_user
    body = client.get(f"{API}/explanations/1/attribution", headers=headers).json()
    assert body["words"] == [] and body["library_paper"] is None and "library" in body["note"]
    assert fake_attribution.attributor.calls == 0


def test_attribution_words_offsets_weights_and_cache(client, fake_attribution, demo_headers):
    headers = demo_headers(DEMO_USER)
    paper_id = top_recommendation(client, headers)
    abstract = client.get(f"{API}/papers/{paper_id}", headers=headers).json()["abstract"]

    first = client.get(f"{API}/explanations/{paper_id}/attribution", headers=headers).json()
    assert first["cached"] is False and first["library_paper"]["id"] != paper_id
    weights = [word["weight"] for word in first["words"]]
    assert weights[0] == 1.0 and all(0 < w <= 1 for w in weights) and weights == sorted(weights, reverse=True)
    for word in first["words"]:
        assert abstract[word["start"]:word["end"]] == word["text"]       # offsets point at the shown abstract

    second = client.get(f"{API}/explanations/{paper_id}/attribution", headers=headers).json()
    assert second["cached"] is True and second["words"] == first["words"]
    assert fake_attribution.attributor.calls == 1


@pytest.fixture(scope="module")
def ranks():
    if not VENUE_RANKS_PATH.exists():
        pytest.skip("venue ranks not built (python -m pipeline.build_venue_ranks)")
    return pd.read_parquet(VENUE_RANKS_PATH)


def test_paper_shows_its_venue_rank(client, ranks, demo_headers):
    row = ranks[ranks["venue_rank"] == "A*"].iloc[0]
    body = client.get(f"{API}/papers/{int(row.paper_id)}", headers=demo_headers(DEMO_USER)).json()
    assert body["venue_rank"] == "A*" and body["venue_rank_source"].startswith("CORE")


def test_unranked_paper_shows_nothing(client, ranks, demo_headers):
    unranked = int(np.setdiff1d(np.arange(200), ranks["paper_id"].to_numpy())[0])
    body = client.get(f"{API}/papers/{unranked}", headers=demo_headers(DEMO_USER)).json()
    assert body["venue_rank"] is None and body["venue_rank_source"] is None


def test_venue_tier_filter_on_search_and_recommendations(client, ranks, demo_headers):
    headers = demo_headers(DEMO_USER)
    search = client.get(f"{API}/papers/search?q=networks&venue_tier=1&limit=20", headers=headers).json()
    assert search["results"] and all(TIER[p["venue_rank"]] == 1 for p in search["results"])
    feed = client.get(f"{API}/recommendations?k=10&venue_tier=2", headers=headers).json()["items"]
    assert feed and all(TIER[item["paper"]["venue_rank"]] <= 2 for item in feed)
    assert client.get(f"{API}/recommendations?venue_tier=5", headers=headers).status_code == 422
    assert client.get(f"{API}/metadata/status", headers=headers).json()["venue_ranks"] is True


def test_venue_rule_explains_top_tier_venues_only(client, ranks, demo_headers):
    headers = demo_headers(DEMO_USER)
    top = int(ranks[ranks["venue_rank"] == "A*"].iloc[0].paper_id)
    rules = client.get(f"{API}/explanations/{top}", headers=headers).json()["rules"]
    venue = [rule for rule in rules if rule["rule_id"] == "venue"]
    assert venue and venue[0]["sentence"].startswith("Published in an A* conference (CORE")
    lower = int(ranks[ranks["venue_rank"] == "B"].iloc[0].paper_id)
    rules = client.get(f"{API}/explanations/{lower}", headers=headers).json()["rules"]
    assert not [rule for rule in rules if rule["rule_id"] == "venue"]
