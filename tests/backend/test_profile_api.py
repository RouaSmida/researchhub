"""Interest profile, topic boosts and mutes, dataset tags and tag filters through the API."""

from __future__ import annotations

import pytest

API = "/api/v1"


def subfields(client, headers) -> list[dict]:
    fields = client.get(f"{API}/taxonomy", headers=headers).json()["fields"]
    return [child for field in fields for child in field["children"]]


def recommended_topics(client, headers, mode="interest") -> list[int]:
    body = client.get(f"{API}/recommendations?mode={mode}", headers=headers).json()
    assert len(body["items"]) == 10
    return [item["paper"]["topic"]["id"] for item in body["items"]]


def test_interest_profile_of_a_demo_user(client, demo_headers):
    profile = client.get(f"{API}/me/interest-profile", headers=demo_headers(503)).json()
    assert profile["library_size"] == 22 and profile["topic_source"] == "openalex"
    assert any("game" in keyword["keyword"] for keyword in profile["keywords"][:5])
    assert sum(topic["share"] for topic in profile["topics"]) == pytest.approx(1, abs=0.01)
    assert 1 <= len(profile["clusters"]) <= 4
    assert sum(cluster["size"] for cluster in profile["clusters"]) == 22
    assert all(1 <= len(cluster["representative_papers"]) <= 3 for cluster in profile["clusters"])
    bubble = profile["bubble"]
    assert 0 <= bubble["bubble_score"] <= 1 and bubble["groups_total"] == 24


def test_profile_of_an_empty_and_of_a_growing_library(client, new_user):
    headers, _, _ = new_user
    empty = client.get(f"{API}/me/interest-profile", headers=headers).json()
    assert empty["bubble"]["bubble_score"] is None and empty["clusters"] == [] and empty["keywords"] == []
    client.post(f"{API}/library/6648", headers=headers)
    one = client.get(f"{API}/me/interest-profile", headers=headers).json()
    assert one["library_size"] == 1 and one["bubble"]["bubble_score"] == 1


def test_mute_boost_and_forget_a_topic(client, demo_headers):
    headers = demo_headers(503)
    nodes = {node["topic_id"]: node["node_id"] for node in subfields(client, headers)}
    before = recommended_topics(client, headers)
    top = max(set(before), key=before.count)

    muted = client.put(f"{API}/profile/interests/{nodes[top]}", headers=headers, json={"weight": -1})
    assert muted.status_code == 200 and muted.json()[0]["status"] == "muted"
    for mode in ["interest", "diversity", "discovery", "trend", "cold_start"]:
        assert top not in recommended_topics(client, headers, mode), mode
    lists = client.get(f"{API}/xai/compare", headers=headers).json()["lists"]
    assert all(paper["topic"]["id"] != top for papers in lists.values() for paper in papers)

    assert client.delete(f"{API}/profile/interests/{nodes[top]}", headers=headers).json() == []
    assert recommended_topics(client, headers) == before

    new_topic = next(topic for topic in nodes if topic not in before)      # "add a topic"
    client.put(f"{API}/profile/interests/{nodes[new_topic]}", headers=headers, json={"weight": 5})
    items = client.get(f"{API}/recommendations", headers=headers).json()["items"]
    boosted = [item for item in items if item["paper"]["topic"]["id"] == new_topic]
    assert boosted and all(item["components"]["interest_boost"] == 1.0 for item in boosted)
    assert all(any(rule["rule_id"] == "interest" for rule in item["explanations"]) for item in boosted)
    detail = client.get(f"{API}/explanations/{boosted[0]['paper']['id']}", headers=headers).json()
    assert detail["final_score"] == pytest.approx(boosted[0]["final_score"], abs=1e-3)
    client.delete(f"{API}/profile/interests/{nodes[new_topic]}", headers=headers)


def test_subfield_choice_wins_over_its_field(client, demo_headers):
    headers = demo_headers(503)
    field = max(client.get(f"{API}/taxonomy", headers=headers).json()["fields"], key=lambda f: len(f["children"]))
    kept = field["children"][0]
    client.put(f"{API}/profile/interests", headers=headers, json={"interests": [
        {"node_id": field["node_id"], "weight": -1}, {"node_id": kept["node_id"], "weight": 5}]})
    topics = set(recommended_topics(client, headers))
    assert kept["topic_id"] in topics
    assert not topics & {child["topic_id"] for child in field["children"][1:]}
    client.put(f"{API}/profile/interests", headers=headers, json={"interests": []})


def test_interest_validation(client, new_user):
    headers, _, _ = new_user
    node = subfields(client, headers)[0]["node_id"]
    assert client.put(f"{API}/profile/interests/{node}", headers=headers, json={"weight": 0}).status_code == 422
    assert client.put(f"{API}/profile/interests/{node}", headers=headers, json={"weight": 50}).status_code == 422
    assert client.put(f"{API}/profile/interests/999999", headers=headers, json={"weight": 1}).status_code == 422


def test_dataset_tags_and_tag_filters(client, new_user):
    headers, _, _ = new_user
    found = client.get(f"{API}/papers/search?tag=folksonomy&limit=5", headers=headers).json()
    assert found["total"] > 0
    paper_id = found["results"][0]["id"]
    detail = client.get(f"{API}/papers/{paper_id}", headers=headers).json()
    # Dataset tags and portal users' tags stay apart (portal tags may exist from an earlier run on the same test database).
    assert "folksonomy" in detail["dataset_tags"]
    assert all(entry["tag"] != "folksonomy" for entry in detail["tags"])

    both = client.get(f"{API}/papers/search?tag=folksonomy&tag=tagging", headers=headers).json()
    assert 0 < both["total"] <= found["total"]
    same = [client.get(f"{API}/papers/search", headers=headers, params={"tag": tag}).json()["total"]
            for tag in ("social-networks", "Social Networks", "social_networks")]
    assert same[0] > 0 and len(set(same)) == 1
    by_keyword = client.get(f"{API}/papers/search?keyword=folksonomy", headers=headers).json()
    assert by_keyword["total"] >= found["total"]                # tag OR phrase in title/abstract

    client.post(f"{API}/tags", headers=headers, json={"paper_id": paper_id, "tag": "zz my own tag"})
    assert client.get(f"{API}/papers/search?tag=zz-my-own-tag", headers=headers).json()["total"] == 1
    assert client.get(f"{API}/papers/search?tag=no-such-tag-xyz", headers=headers).json()["total"] == 0


def test_a_removed_paper_does_not_come_back(client, demo_headers):
    headers = demo_headers(2000)
    paper_id = client.get(f"{API}/library", headers=headers).json()["papers"][0]["paper"]["id"]
    client.delete(f"{API}/library/{paper_id}", headers=headers)
    for strategy in ["hybrid", "tfidf", "specter2", "itemknn", "als"]:
        items = client.get(f"{API}/recommendations?strategy={strategy}&k=50", headers=headers).json()["items"]
        assert paper_id not in {item["paper"]["id"] for item in items}
