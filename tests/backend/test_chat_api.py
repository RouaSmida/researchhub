"""Assistant API: auth, rate limit (10/min), storage and deletion of history, citations, the paper
context, extractive fallback, and the never-recommend rule through the recommend tool.

The LLM is a scripted fake and dense retrieval is off, so these tests need no network or torch model.
"""

from __future__ import annotations

import pytest

from engine.grounding import NOT_IN_SOURCES
from engine.llm import LLMError, LLMReply, ToolCall

API = "/api/v1"
DEMO_USER = 7


class ScriptedLLM:
    name = "scripted"
    model = "fake"

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def generate(self, system, messages, tools=None, force_tool=False):
        self.requests.append(messages)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def assistant(client):
    """Install a ChatService with a replaceable LLM (None = extractive) and BM25-only retrieval."""
    from backend.app.services.chat import ChatService

    app = client.app
    previous = getattr(app.state, "chat_service", None)
    service = getattr(app.state, "_test_chat_service", None)
    if service is None:
        service = ChatService(app.state.engine, llm=None, use_llm_from_settings=False, dense=False)
        app.state._test_chat_service = service
    service.llm = None
    app.state.chat_service = service
    yield service
    app.state.chat_service = previous


def test_chat_requires_login(client, assistant):
    assert client.post(f"{API}/chat", json={"message": "hello"}).status_code == 401
    assert client.get(f"{API}/chat/history").status_code == 401
    assert client.delete(f"{API}/chat/history").status_code == 401


def test_chat_answers_with_checked_citations_and_stores_history(client, assistant, new_user):
    headers, _, _ = new_user
    assistant.llm = ScriptedLLM([
        LLMReply("", [ToolCall("search_papers", {"query": "scale-free networks degree distribution"}, "c1")]),
        LLMReply("PLACEHOLDER"),
    ])
    # The second reply cites the first retrieved paper and an invented one; fill it in once we know the hit.
    hits = assistant.retriever.retrieve("scale-free networks degree distribution")
    real = hits[0].chunk.paper_id
    assistant.llm.script[1] = LLMReply(f"Their degree distribution is a power law [P{real}], see also [P999999].")

    response = client.post(f"{API}/chat", json={"message": "What is the degree distribution of scale-free networks?"},
                           headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "llm" and body["removed_ids"] == [999999]
    assert [c["paper_id"] for c in body["cited"]] == [real] and "[P999999]" not in body["answer"]
    assert body["steps"][0]["name"] == "search_papers"

    history = client.get(f"{API}/chat/history", headers=headers).json()
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[1]["cited"][0]["paper_id"] == real and history[1]["cited"][0]["title"]
    assert history[1]["steps"][0]["name"] == "search_papers"


def test_users_see_and_delete_only_their_own_history(client, assistant, new_user, demo_headers):
    headers, _, _ = new_user
    other = demo_headers(DEMO_USER)
    client.delete(f"{API}/chat/history", headers=other)
    client.post(f"{API}/chat", json={"message": "What is known about protein folding?"}, headers=headers)
    assert client.get(f"{API}/chat/history", headers=other).json() == []
    assert client.delete(f"{API}/chat/history", headers=headers).json() == {"deleted": 2}
    assert client.get(f"{API}/chat/history", headers=headers).json() == []


def test_chat_rate_limit_is_10_per_minute(client, assistant, new_user):
    headers, _, _ = new_user
    codes = [client.post(f"{API}/chat", json={"message": "protein folding"}, headers=headers).status_code
             for _ in range(11)]
    assert codes[:10] == [200] * 10 and codes[10] == 429


def test_llm_failure_falls_back_to_extractive(client, assistant, new_user):
    headers, _, _ = new_user
    assistant.llm = ScriptedLLM([LLMError("HTTP 429: quota exhausted")])
    body = client.post(f"{API}/chat", json={"message": "What is known about scale-free networks and power laws?"},
                       headers=headers).json()
    assert body["mode"] == "extractive" and "429" in body["fallback_reason"]
    assert body["cited"] and all(f"[P{c['paper_id']}]" in body["answer"] for c in body["cited"])


def test_unanswerable_question_is_refused(client, assistant, new_user):
    headers, _, _ = new_user
    assistant.llm = ScriptedLLM([LLMReply("", [ToolCall("search_papers", {"query": "boiling point nitrogen Mars"})]),
                                 LLMReply(NOT_IN_SOURCES)])
    body = client.post(f"{API}/chat", json={"message": "Boiling point of nitrogen on Mars?"}, headers=headers).json()
    assert body["refused"] and not body["uncited"] and body["cited"] == []


def test_ask_about_this_paper_passes_the_paper_context(client, assistant, new_user):
    headers, _, _ = new_user
    llm = ScriptedLLM([LLMReply(NOT_IN_SOURCES)])
    assistant.llm = llm
    client.post(f"{API}/chat", json={"message": "What is this paper about?", "paper_id": 42}, headers=headers)
    assert "P42" in llm.requests[0][-1]["text"]


def test_explain_answer_uses_the_rule_evidence(client, assistant, demo_headers):
    headers = demo_headers(DEMO_USER)
    top = client.get(f"{API}/recommendations?k=1", headers=headers).json()["items"][0]
    paper_id = top["paper"]["id"]
    body = client.post(f"{API}/chat", json={"message": f"Why was P{paper_id} recommended to me?"}, headers=headers).json()
    assert body["mode"] == "extractive" and body["steps"][0]["name"] == "explain"
    for rule in top["explanations"]:
        assert rule["sentence"] in body["answer"]
    assert body["cited"][0]["paper_id"] == paper_id


def test_recommend_tool_never_returns_a_library_paper(client, assistant, demo_headers):
    headers = demo_headers(DEMO_USER)
    library = {entry["paper"]["id"] for entry in client.get(f"{API}/library", headers=headers).json()["papers"]}
    for question in ["Recommend papers for me", "Find recent papers outside my usual topics",
                     "Find papers on protein interaction networks outside my usual topics"]:
        body = client.post(f"{API}/chat", json={"message": question}, headers=headers).json()
        assert body["steps"][0]["name"] == "recommend"
        cited = {c["paper_id"] for c in body["cited"]}
        assert cited and not cited & library


def test_status_never_exposes_the_key(client, assistant, new_user):
    headers, _, _ = new_user
    body = client.get(f"{API}/chat/status", headers=headers).json()
    assert body["ready"] and "key" not in str(body).lower()
