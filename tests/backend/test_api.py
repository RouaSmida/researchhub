"""API tests: auth, roles, recommendations (demo, new, cold-start users), downvotes, rate limits."""

from __future__ import annotations

from tests.backend.conftest import ENV, auth

API = "/api/v1"
GAME_PAPERS = [6648, 5742, 10428]   # papers recommended to demo user 503 (games / interaction design)


# ---------------------------------------------------------------------- auth
def test_register_login_refresh(client, new_user):
    headers, tokens, email = new_user
    assert tokens["token_type"] == "bearer" and tokens["expires_in"] == 15 * 60
    me = client.get(f"{API}/me", headers=headers).json()
    assert me["email"] == email and me["role"] == "researcher" and "password_hash" not in me

    login = client.post(f"{API}/auth/login", json={"email": email, "password": "a-long-password"})
    assert login.status_code == 200
    refreshed = client.post(f"{API}/auth/refresh", json={"refresh_token": login.json()["refresh_token"]})
    assert refreshed.status_code == 200
    assert client.get(f"{API}/me", headers=auth(refreshed.json())).status_code == 200


def test_duplicate_email_and_wrong_password(client, new_user):
    _, _, email = new_user
    again = client.post(f"{API}/auth/register", json={"email": email, "password": "another-password"})
    assert again.status_code == 409
    wrong = client.post(f"{API}/auth/login", json={"email": email, "password": "wrong-password"})
    assert wrong.status_code == 401


def test_password_rules(client):
    too_short = client.post(f"{API}/auth/register", json={"email": "short@example.org", "password": "1234567"})
    too_long = client.post(f"{API}/auth/register", json={"email": "long@example.org", "password": "é" * 40})  # 80 bytes
    assert too_short.status_code == 422 and too_long.status_code == 422
    login = client.post(f"{API}/auth/login", json={"email": "long@example.org", "password": "x" * 100})
    assert login.status_code == 401


def test_refresh_token_is_not_an_access_token(client, new_user):
    _, tokens, _ = new_user
    as_access = {"Authorization": f"Bearer {tokens['refresh_token']}"}
    assert client.get(f"{API}/me", headers=as_access).status_code == 401
    as_refresh = client.post(f"{API}/auth/refresh", json={"refresh_token": tokens["access_token"]})
    assert as_refresh.status_code == 401


def test_401_without_or_with_bad_token(client):
    for path in ["/me", "/recommendations", "/library", "/papers/search?q=networks", "/xai/compare"]:
        assert client.get(f"{API}{path}").status_code == 401, path
    bad = {"Authorization": "Bearer not.a.jwt"}
    assert client.get(f"{API}/me", headers=bad).status_code == 401
    assert client.get(f"{API}/health").status_code == 200   # the one public route


def test_403_for_non_admin_on_admin_routes(client, new_user, admin_headers):
    headers, _, _ = new_user
    assert client.get(f"{API}/metrics/offline", headers=headers).status_code == 403
    assert client.get(f"{API}/metrics/live", headers=headers).status_code == 403
    assert client.get(f"{API}/xai/compare?user_id=503", headers=headers).status_code == 403
    offline = client.get(f"{API}/metrics/offline", headers=admin_headers)
    assert offline.status_code == 200 and "warm_val" in offline.json()
    assert client.get(f"{API}/metrics/live", headers=admin_headers).status_code == 200
    assert client.get(f"{API}/xai/compare?user_id=503", headers=admin_headers).status_code == 200


# ---------------------------------------------------------- recommendations
def check_items(body: dict, k: int = 10) -> list[dict]:
    items = body["items"]
    assert len(items) == k
    assert len({item["paper"]["id"] for item in items}) == k
    for item in items:
        assert abs(sum(item["components"].values()) - item["final_score"]) < 1e-3 or body["mode"] != "interest"
    return items


def test_demo_user_gets_10_explained_recommendations(client, demo_headers):
    body = client.get(f"{API}/recommendations?mode=interest", headers=demo_headers(503)).json()
    assert body["mode"] == "interest" and body["library_size"] == 22
    items = check_items(body)
    assert all(item["explanations"] for item in items), "every item should carry at least one rule sentence"
    assert items[0]["paper"]["id"] == 6648      # same top paper as pipeline/explain_example.py

    library = {entry["paper"]["id"] for entry in client.get(f"{API}/library", headers=demo_headers(503)).json()["papers"]}
    assert not library & {item["paper"]["id"] for item in items}


def test_new_user_after_saving_3_papers(client, new_user):
    headers, _, _ = new_user
    for paper_id in GAME_PAPERS:
        assert client.post(f"{API}/library/{paper_id}", headers=headers).status_code == 201
    body = client.get(f"{API}/recommendations", headers=headers).json()
    assert body["mode"] == "interest" and body["library_size"] == 3
    items = check_items(body)
    assert not set(GAME_PAPERS) & {item["paper"]["id"] for item in items}
    assert any(item["components"]["als"] > 0 for item in items), "ALS fold-in should score a new user"
    assert sum(bool(item["explanations"]) for item in items) >= 8


def test_cold_start_from_interests_only(client, new_user):
    headers, _, _ = new_user
    taxonomy = client.get(f"{API}/taxonomy", headers=headers).json()
    chosen = taxonomy["fields"][0]["children"][:2]
    response = client.put(f"{API}/profile/interests", headers=headers,
                          json={"interests": [{"node_id": node["node_id"]} for node in chosen]})
    assert response.status_code == 200 and len(response.json()) == 2

    body = client.get(f"{API}/recommendations", headers=headers).json()
    assert body["mode"] == "cold_start" and body["library_size"] == 0
    items = check_items(body)
    chosen_topics = {node["topic_id"] for node in chosen}
    in_chosen = [item for item in items if item["paper"]["topic"]["id"] in chosen_topics]
    assert len(in_chosen) >= 7
    assert all(any(rule["rule_id"] == "interest" for rule in item["explanations"]) for item in in_chosen)


def test_cold_start_without_anything_falls_back_to_popular(client, new_user):
    headers, _, _ = new_user
    body = client.get(f"{API}/recommendations", headers=headers).json()
    assert body["mode"] == "cold_start"
    assert {item["reason"] for item in check_items(body)} == {"popular_in_topics"}


def test_cold_start_from_a_research_sentence(client, new_user):
    """The onboarding sentence alone gives relevant, honestly explained papers."""
    headers, _, _ = new_user
    sentence = "I study  protein folding with molecular dynamics simulations"
    me = client.patch(f"{API}/me", headers=headers, json={"research_statement": sentence}).json()
    assert me["research_statement"] == " ".join(sentence.split())

    body = client.get(f"{API}/recommendations", headers=headers).json()
    assert body["mode"] == "cold_start"
    items = check_items(body)
    assert {item["reason"] for item in items} == {"profile"}
    for item in items:
        sentences = [rule["sentence"] for rule in item["explanations"] if rule["rule_id"] == "interest"]
        assert any("your research description" in text for text in sentences)

    # No known word: the sentence is ignored instead of ranking every paper with a score of 0.
    client.patch(f"{API}/me", headers=headers, json={"research_statement": "zzzz qqqq"})
    body = client.get(f"{API}/recommendations", headers=headers).json()
    assert {item["reason"] for item in check_items(body)} == {"popular_in_topics"}
    assert client.patch(f"{API}/me", headers=headers, json={"research_statement": "  "}).json()["research_statement"] is None


def test_paper_cards_carry_tags_and_authors(client, new_user):
    headers, _, _ = new_user
    client.post(f"{API}/tags", headers=headers, json={"paper_id": 6648, "tag": "zz card test"})
    items = client.get(f"{API}/papers/search?q=games&limit=20", headers=headers).json()["results"]
    assert all(len(paper["top_tags"]) <= 3 and paper["authors"] == [] for paper in items)
    assert any(paper["top_tags"] for paper in items)
    detail = client.get(f"{API}/papers/6648", headers=headers).json()
    assert detail["top_tags"][0] == "zz card test"      # a portal tag is shown before the dataset tags


def test_metadata_status_is_off_before_enrichment(client, new_user):
    headers, _, _ = new_user
    status = client.get(f"{API}/metadata/status", headers=headers).json()
    assert status == {"authors": False, "years": False, "year_min": None, "year_max": None, "doc_types": [],
                      "retractions": False, "trends": False}


def test_downvoted_paper_is_excluded_immediately(client, demo_headers):
    headers = demo_headers(1000)
    first = client.get(f"{API}/recommendations", headers=headers).json()["items"][0]["paper"]["id"]
    vote = client.post(f"{API}/feedback", headers=headers,
                       json={"paper_id": first, "vote": -1, "reason": "not my field", "strategy": "hybrid", "mode": "interest"})
    assert vote.status_code == 201
    after = client.get(f"{API}/recommendations", headers=headers).json()
    assert first not in {item["paper"]["id"] for item in after["items"]}
    assert after["excluded_downvoted"] == 1
    # A later thumbs up wins (latest vote counts): the paper can come back.
    client.post(f"{API}/feedback", headers=headers, json={"paper_id": first, "vote": 1})
    body = client.get(f"{API}/recommendations", headers=headers).json()
    assert body["excluded_downvoted"] == 0
    assert {item["paper"]["id"]: item["my_vote"] for item in body["items"]}[first] == 1


def test_withdrawing_a_vote_brings_the_paper_back(client, demo_headers):
    headers = demo_headers(1001)
    first = client.get(f"{API}/recommendations", headers=headers).json()["items"][0]["paper"]["id"]
    client.post(f"{API}/feedback", headers=headers, json={"paper_id": first, "vote": -1})
    assert client.get(f"{API}/recommendations", headers=headers).json()["items"][0]["paper"]["id"] != first
    assert client.delete(f"{API}/feedback/{first}", headers=headers).json()["withdrawn"] == 1
    back = client.get(f"{API}/recommendations", headers=headers).json()["items"][0]
    assert back["paper"]["id"] == first and back["my_vote"] is None


def test_modes_and_strategies(client, demo_headers):
    headers = demo_headers(503)
    for mode in ["diversity", "discovery", "trend"]:
        body = client.get(f"{API}/recommendations?mode={mode}&explore=0.3&trend=0.5", headers=headers).json()
        assert body["mode"] == mode and len(body["items"]) == 10
    for strategy in ["tfidf", "specter2", "itemknn", "als"]:
        body = client.get(f"{API}/recommendations?strategy={strategy}", headers=headers).json()
        assert len(body["items"]) == 10
        assert all(value == 0 for key, value in body["items"][0]["components"].items() if key != strategy)
    assert client.get(f"{API}/recommendations?mode=nonsense", headers=headers).status_code == 422


def test_explanation_and_compare_for_self(client, demo_headers):
    headers = demo_headers(503)
    explanation = client.get(f"{API}/explanations/6648", headers=headers).json()
    assert explanation["in_candidates"] and {r["rule_id"] for r in explanation["rules"]} >= {"keywords", "community"}
    assert abs(sum(explanation["contribution_share"].values()) - 1) < 1e-3
    compare = client.get(f"{API}/xai/compare", headers=headers).json()
    assert set(compare["lists"]) == {"TF-IDF", "SPECTER2", "ItemKNN", "ALS", "Hybrid"}
    assert len(compare["overlap"]) == 10


def test_xai_lists_equal_each_strategy_recommending_alone(client):
    """The columns come from the hybrid's candidate table: same lists as running every model separately."""
    from backend.app.main import app
    from backend.app.services.engine import STRATEGY_LABELS, UserContext
    from engine.compare import compare_strategies
    engine = app.state.engine
    models = {STRATEGY_LABELS[key]: model for key, model in engine.generators.items()} | {"Hybrid": engine.hybrid}
    for user_id in (503, 2315, 4783, 42, 886):
        context = UserContext(user_id, engine.hybrid.seen_items(user_id), library_is_train=True)
        assert engine.compare(context)["lists"] == compare_strategies(user_id, models)["lists"], user_id


def test_xai_paper_agrees_with_the_columns(client, demo_headers):
    headers = demo_headers(503)
    compare = client.get(f"{API}/xai/compare", headers=headers).json()
    labels = {"tfidf": "TF-IDF", "specter2": "SPECTER2", "itemknn": "ItemKNN", "als": "ALS", "hybrid": "Hybrid"}
    for paper_id in list(compare["paper_in_n_lists"])[:8]:
        view = client.get(f"{API}/xai/papers/{paper_id}", headers=headers).json()
        for strategy in view["strategies"]:
            column = [paper["id"] for paper in compare["lists"][labels[strategy["strategy"]]]]
            if int(paper_id) in column:
                assert strategy["rank"] == column.index(int(paper_id)) + 1
            else:
                assert strategy["rank"] is None or strategy["rank"] > 10
        assert sum(view["components"].values()) > 0
    keywords = next(s for s in client.get(f"{API}/xai/papers/6648", headers=headers).json()["strategies"] if s["strategy"] == "tfidf")
    assert [rule["rule_id"] for rule in keywords["rules"]] == ["keywords"]


def test_xai_edge_cases(client, new_user):
    """An empty library has nothing to compare; a saved paper is not ranked; an unknown paper is a 404."""
    headers, _, _ = new_user
    empty = client.get(f"{API}/xai/compare", headers=headers).json()
    assert empty["lists"] == {} and empty["library_size"] == 0 and empty["note"]
    assert all(s["rank"] is None for s in client.get(f"{API}/xai/papers/42", headers=headers).json()["strategies"])
    client.post(f"{API}/library/42", headers=headers)
    saved = client.get(f"{API}/xai/papers/42", headers=headers).json()
    assert saved["in_library"] and all(s["rank"] is None for s in saved["strategies"])
    assert client.get(f"{API}/xai/papers/999999", headers=headers).status_code == 404


def test_only_admins_see_another_user(client, new_user, admin_headers, demo_headers):
    headers, _, _ = new_user
    for path in ("/recommendations?user_id=503", "/xai/compare?user_id=503", "/xai/papers/6648?user_id=503"):
        assert client.get(f"{API}{path}", headers=headers).status_code == 403, path
        as_admin = client.get(f"{API}{path}", headers=admin_headers).json()
        as_themselves = client.get(f"{API}{path.split('?')[0]}", headers=demo_headers(503)).json()
        assert as_admin == as_themselves and as_admin["user_id"] == 503, path
    assert client.get(f"{API}/xai/compare?user_id=77777", headers=admin_headers).status_code == 404


# ------------------------------------------------------------ papers + living
def test_search_detail_similar(client, new_user):
    headers, _, _ = new_user
    search = client.get(f"{API}/papers/search?q=collaborative filtering&limit=5", headers=headers).json()
    assert search["total"] > 0 and len(search["results"]) == 5
    assert "collaborative" in search["results"][0]["title"].lower() or search["total"] > 5
    paper_id = search["results"][0]["id"]
    detail = client.get(f"{API}/papers/{paper_id}", headers=headers).json()
    assert detail["id"] == paper_id and detail["abstract"]
    similar = client.get(f"{API}/papers/{paper_id}/similar?k=5", headers=headers).json()
    assert len(similar["similar"]) == 5 and paper_id not in {s["paper"]["id"] for s in similar["similar"]}
    assert client.get(f"{API}/papers/999999", headers=headers).status_code == 404


def test_library_tags_ratings_and_live_counters(client, new_user, admin_headers):
    headers, _, _ = new_user
    before = client.get(f"{API}/metrics/live", headers=admin_headers).json()
    client.post(f"{API}/library/42", headers=headers)
    assert client.delete(f"{API}/library/42", headers=headers).status_code == 200
    assert client.get(f"{API}/library", headers=headers).json()["size"] == 0
    assert client.post(f"{API}/tags", headers=headers, json={"paper_id": 42, "tag": "  Network Science "}).status_code == 201
    assert client.get(f"{API}/tags?paper_id=42", headers=headers).json()["tags"][0]["tag"] == "network science"
    assert client.post(f"{API}/explanations/42/rating", headers=headers, json={"helpful": True}).status_code == 201
    after = client.get(f"{API}/metrics/live", headers=admin_headers).json()
    assert after["portal_saves"] == before["portal_saves"] + 1 and after["tags"] == before["tags"] + 1


def test_not_implemented_yet(client, new_user):
    headers, _, _ = new_user
    assert client.post(f"{API}/chat", headers=headers).status_code == 501
    assert client.post(f"{API}/papers/import", headers=headers).status_code == 501


# ------------------------------------------------------------- rate limiting
def test_login_rate_limit_returns_429(client):
    statuses = [client.post(f"{API}/auth/login", json={"email": "nobody@example.org", "password": "x"}).status_code
                for _ in range(11)]
    assert statuses[:10] == [401] * 10
    assert statuses[10] == 429


def test_default_rate_limit_60_per_minute(client, new_user):
    headers, _, _ = new_user
    statuses = [client.get(f"{API}/me", headers=headers).status_code for _ in range(61)]
    assert statuses.count(200) == 60 and statuses[-1] == 429


def test_response_time_header(client):
    assert client.get(f"{API}/health").headers["X-Response-Time"].endswith("ms")


# ------------------------------------------------- stage 9: paper page, search, contributions
def test_search_filters_combine(client, new_user):
    headers, _, _ = new_user
    def search(**params):
        response = client.get(f"{API}/papers/search", headers=headers, params=params | {"limit": 100})
        assert response.status_code == 200, response.text
        return response.json()

    by_title = search(title="Filtering collaborative")          # any order, any case
    assert by_title["total"] > 0
    assert all("collaborative" in p["title"].lower() and "filtering" in p["title"].lower() for p in by_title["results"])
    assert search(title="100%_")["total"] == 0                  # % and _ are plain characters
    one, both = search(keyword="recommender"), search(keyword=["recommender", "trust"])
    assert 0 < both["total"] < one["total"]
    node = client.get(f"{API}/taxonomy", headers=headers).json()["fields"][0]["children"][0]
    in_topic = search(field=node["node_id"])
    assert in_topic["total"] == node["n_papers"] and {p["topic"]["id"] for p in in_topic["results"]} == {node["topic_id"]}
    everything = search()["total"]
    assert search(exclude_retracted=True)["total"] == everything   # unknown retraction status is kept
    assert search(author="anyone")["total"] == 0                   # no authors before the enrichment
    assert client.get(f"{API}/papers/search?keyword=%20", headers=headers).status_code == 422


def test_explanation_evidence_names_library_papers(client, demo_headers):
    headers = demo_headers(503)
    library = {e["paper"]["id"]: e["paper"]["title"] for e in client.get(f"{API}/library", headers=headers).json()["papers"]}
    rules = {r["rule_id"]: r for r in client.get(f"{API}/explanations/6648", headers=headers).json()["rules"]}
    close = rules["similar_paper"]["evidence_papers"]
    assert len(close) == 1 and library[close[0]["id"]] == close[0]["title"]
    # A paper of the library is explained by the OTHER papers, never by itself.
    saved = next(iter(library))
    body = client.get(f"{API}/explanations/{saved}", headers=headers).json()
    assert body["in_library"] and not body["in_candidates"]
    assert all(p["id"] != saved for rule in body["rules"] for p in rule["evidence_papers"])


def test_explanation_agrees_with_the_list_it_came_from(client, demo_headers, new_user):
    """Feed card and paper page show the same reasons and the same bar, in every mode."""
    headers = demo_headers(503)
    new_headers, _, _ = new_user
    client.patch(f"{API}/me", headers=new_headers, json={"research_statement": "protein folding simulations"})
    cases = [(headers, "hybrid", "interest"), (headers, "als", "diversity"), (headers, "hybrid", "discovery"),
             (new_headers, "hybrid", "cold_start")]
    for case_headers, strategy, mode in cases:
        query = f"strategy={strategy}&mode={mode}"
        for item in client.get(f"{API}/recommendations?{query}&k=3", headers=case_headers).json()["items"]:
            page = client.get(f"{API}/explanations/{item['paper']['id']}?{query}", headers=case_headers).json()
            assert page["mode"] == mode and page["in_candidates"]
            assert [r["sentence"] for r in page["rules"]] == [r["sentence"] for r in item["explanations"]]
            assert page["components"] == item["components"]


def test_citation_links_are_symmetric(client, new_user):
    headers, _, _ = new_user
    links = client.get(f"{API}/papers/0/citations?k=50", headers=headers).json()
    assert links["total"] >= len(links["papers"]) > 0
    other = links["papers"][0]["id"]
    back = client.get(f"{API}/papers/{other}/citations?k=50", headers=headers).json()
    assert back["total"] > 50 or 0 in {p["id"] for p in back["papers"]}


def test_contributions_count_each_paper_once(client, new_user):
    headers, _, _ = new_user
    assert client.get(f"{API}/me/contributions", headers=headers).json() == {"saves": 0, "votes": 0, "tags": 0, "ratings": 0}
    client.post(f"{API}/library/42", headers=headers)
    for vote in (1, -1):
        client.post(f"{API}/feedback", headers=headers, json={"paper_id": 42, "vote": vote})
    client.post(f"{API}/tags", headers=headers, json={"paper_id": 42, "tag": "one"})
    for helpful in (True, False):
        client.post(f"{API}/explanations/42/rating", headers=headers, json={"helpful": helpful})
    assert client.get(f"{API}/me/contributions", headers=headers).json() == {"saves": 1, "votes": 1, "tags": 1, "ratings": 1}
    assert client.get(f"{API}/papers/42", headers=headers).json()["my_vote"] == -1
    assert client.get(f"{API}/explanations/42", headers=headers).json()["my_rating"] is False
    assert client.get(f"{API}/library", headers=headers).json()["papers"][0]["saved_at"]
