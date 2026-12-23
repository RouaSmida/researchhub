"""Assistant tests without network or model downloads: retrieval, citation post-check, agent routing,
refusal, extractive fallback, the tool budget and the Gemini provider (HTTP mocked). The LLM is always
a scripted fake or an httpx.MockTransport."""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from engine import llm as llm_module
from engine.agent import MAX_TOOL_CALLS, Agent, ToolResult, clean_args, route
from engine.grounding import NOT_IN_SOURCES, extractive_answer, idf_lookup, is_refusal, post_check
from engine.llm import GeminiProvider, LLMError, LLMReply, ToolCall, make_provider, post_with_retries
from engine.rag import Chunk, HybridRetriever, RetrievalFilters, clean_text, reciprocal_rank_fusion

TEXTS = [
    ("Scale-free networks", "The degree distribution of scale-free networks follows a power law. Hubs dominate.", 2001, 10),
    ("Protein folding dynamics", "Molecular dynamics simulations reveal protein folding pathways in water.", 2006, 20),
    ("Gene regulatory networks", "Gene regulatory networks control expression. Network motifs recur in E. coli.", 2004, 20),
    ("Collaborative filtering", "Matrix factorization predicts ratings for recommender systems from user data.", 2009, 30),
    ("Retracted folding claim", "A protein folding result that was later retracted by the authors.", 2007, 20),
]


def make_chunks() -> list[Chunk]:
    return [Chunk(i, title, abstract, year, (f"Author {i}",), subfield, f"subfield {subfield}")
            for i, (title, abstract, year, subfield) in enumerate(TEXTS)]


class FakeEncoder:
    """A 'dense' encoder: one-hot vectors keyed on a word, so dense ranking is predictable."""

    available = True
    loaded = True
    words = ["scale-free", "protein", "gene", "recommender", "retracted"]

    def encode(self, query: str) -> np.ndarray:
        vector = np.array([1.0 if word in query.lower() else 0.0 for word in self.words]) + 0.01
        return (vector / np.linalg.norm(vector)).astype(np.float32)


def make_retriever(dense: bool = True) -> HybridRetriever:
    paper_vectors = np.eye(len(TEXTS), dtype=np.float32)
    import pandas as pd
    metadata = pd.DataFrame({"is_retracted": [False, False, False, False, True]})
    return HybridRetriever(make_chunks(), paper_vectors, metadata, FakeEncoder() if dense else None)


# ----------------------------------------------------------------------------- retrieval
def test_clean_text_removes_bibtex_leftovers():
    assert clean_text(r"{\textlessI\textgreater}Visual{\textless/I\textgreater} \& Barab\'{a}si $\alpha$") == \
        "Visual & Barabasi alpha"


def test_bm25_finds_the_matching_paper():
    hits = make_retriever(dense=False).retrieve("power law degree distribution", k=3, method="bm25")
    assert hits[0].chunk.paper_id == 0
    assert hits[0].dense_rank is None


def test_rrf_prefers_items_ranked_well_in_both_lists():
    fused = reciprocal_rank_fusion([np.array([1, 2, 3]), np.array([2, 1, 4])])
    assert fused[1] == pytest.approx(fused[2])          # ranks (1, 2) and (2, 1) tie
    assert fused[1] > fused[3] == pytest.approx(fused[4])   # in both lists beats in one; 3 and 4 are both rank 3 once


def test_hybrid_uses_both_lists_and_respects_filters():
    retriever = make_retriever()
    hits = retriever.retrieve("protein folding", k=8)
    ids = [hit.chunk.paper_id for hit in hits]
    assert ids[0] == 1
    assert 4 not in ids                                   # retracted papers are excluded by default
    assert all(hit.bm25_rank or hit.dense_rank for hit in hits)
    recent = retriever.retrieve("networks", RetrievalFilters(year_min=2003), k=8)
    assert all(hit.chunk.year >= 2003 for hit in recent)
    only_bio = retriever.retrieve("networks", RetrievalFilters(subfield_ids=[20]), k=8)
    assert {hit.chunk.subfield_id for hit in only_bio} == {20}


def test_library_scope_restricts_to_given_papers():
    hits = make_retriever().retrieve("networks", RetrievalFilters(only_paper_ids=[2, 3]), k=8)
    assert {hit.chunk.paper_id for hit in hits} <= {2, 3}


def test_dense_falls_back_to_bm25_without_encoder():
    hits = make_retriever(dense=False).retrieve("protein folding", k=3, method="dense")
    assert hits and hits[0].chunk.paper_id == 1


# ----------------------------------------------------------------------------- grounding
def test_post_check_removes_citations_not_retrieved():
    checked = post_check("Hubs dominate [P0]. Folding is fast [P99]. Both [P0, P1].", allowed_ids={0, 1})
    assert checked.cited_ids == [0, 1]
    assert checked.removed_ids == [99]
    assert "[P99]" not in checked.text and "[P0][P1]" in checked.text
    assert not checked.uncited


def test_post_check_links_bare_ids_of_retrieved_papers_only():
    checked = post_check("Paper P2 was recommended; P99 was not retrieved.", allowed_ids={2})
    assert checked.cited_ids == [2] and "[P2]" in checked.text and "[P99]" not in checked.text
    assert not checked.uncited


def test_post_check_flags_uncited_answer_but_not_refusal():
    assert post_check("Networks are scale-free.", allowed_ids={0}).uncited
    refusal = post_check(NOT_IN_SOURCES, allowed_ids={0})
    assert refusal.refused and not refusal.uncited


def test_refusal_detection():
    assert is_refusal("The papers do not contain information about Mars.")
    assert not is_refusal("Scale-free networks have hubs [P0].")


def test_extractive_answer_quotes_with_citations_and_refuses_off_topic():
    retriever = make_retriever()
    analyzer = retriever.bm25.vectorizer.build_analyzer()
    idf = idf_lookup(retriever.bm25)
    chunks = [hit.chunk for hit in retriever.retrieve("degree distribution power law", k=3)]
    answer = extractive_answer("degree distribution power law", chunks, analyzer, idf)
    assert answer.cited_ids[0] == 0 and "power law" in answer.text and "[P0]" in answer.text
    off_topic = extractive_answer("boiling point of nitrogen on mars", chunks, analyzer, idf)
    assert off_topic.refused


# ----------------------------------------------------------------------------- agent
class FakeToolbox:
    """Records calls; search returns the retriever's hits, explain returns fixed rule evidence."""

    def __init__(self):
        self.retriever = make_retriever()
        self.calls: list[tuple[str, dict]] = []

    def analyzer(self):
        return self.retriever.bm25.vectorizer.build_analyzer()

    def idf(self):
        return idf_lookup(self.retriever.bm25)

    def search_papers(self, query, year_min=None, year_max=None, subfield=None, scope="all"):
        self.calls.append(("search_papers", {"query": query, "scope": scope}))
        only = [0, 2] if scope == "library" else None
        chunks = [h.chunk for h in self.retriever.retrieve(query, RetrievalFilters(year_min=year_min, only_paper_ids=only))]
        return ToolResult({"query": query, "papers": [{"id": f"P{c.paper_id}"} for c in chunks]}, chunks,
                          f"searched {len(chunks)} papers")

    def recommend(self, mode="interest", strategy="hybrid", k=5, year_min=None, year_max=None, topic=None):
        self.calls.append(("recommend", {"mode": mode, "year_min": year_min, "topic": topic}))
        chunk = self.retriever.chunks[3]
        return ToolResult({"mode": mode, "topic": topic, "papers": [
            {"paper_id": 3, "title": chunk.title, "year": chunk.year, "reasons": ["outside your usual topics"]}]},
            [chunk], "ran the recommender")

    def explain(self, paper_id):
        self.calls.append(("explain", {"paper_id": paper_id}))
        chunk = self.retriever.chunks[paper_id]
        return ToolResult({"paper": {"paper_id": paper_id, "title": chunk.title},
                           "rules": [{"rule": "keywords", "sentence": "It shares the keywords network, degree."}],
                           "contribution_shares": {"als": 0.7, "tfidf": 0.3}}, [chunk], f"read the explanation of P{paper_id}")

    def get_profile(self):
        self.calls.append(("get_profile", {}))
        return ToolResult({"library_size": 2, "keywords": ["network"], "topics": [{"name": "Networks", "share": 1.0}],
                           "bubble": {"score": 0.9, "groups_covered": 1, "groups_total": 24}}, [], "read your profile")

    def get_trends(self, subfield=None):
        self.calls.append(("get_trends", {"subfield": subfield}))
        return ToolResult({"subfields": [{"name": "Genetics", "trend_score": 0.4}]}, [], "read the trends")


class ScriptedLLM:
    """Replies from a script: each item is an LLMReply, or an exception to raise."""

    name = "scripted"
    model = "fake"

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def generate(self, system, messages, tools=None, force_tool=False):
        self.requests.append({"messages": list(messages), "tools": tools, "force_tool": force_tool})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.mark.parametrize("question, tool, expected", [
    ("Why was P2 recommended to me?", "explain", {"paper_id": 2}),
    ("Find recent papers on gene networks outside my usual topics", "recommend",
     {"mode": "discovery", "year_min": 2005, "topic": "gene networks"}),
    ("What are my main research interests?", "get_profile", {}),
    ("Summarise what my library says about networks", "search_papers", {"scope": "library"}),
    ("Which subfields are growing?", "get_trends", {}),
    ("What is known about protein folding?", "search_papers", {"scope": "all"}),
])
def test_keyword_router_picks_the_right_tool(question, tool, expected):
    name, args = route(question)[0]
    assert name == tool
    for key, value in expected.items():
        assert args[key] == value


def test_extractive_agent_explains_from_evidence_only():
    toolbox = FakeToolbox()
    answer = Agent(toolbox, llm=None).run("Why was P2 recommended to me?")
    assert answer.mode == "extractive" and toolbox.calls[0] == ("explain", {"paper_id": 2})
    assert "It shares the keywords network, degree." in answer.text
    assert [c["paper_id"] for c in answer.cited] == [2]


def test_llm_agent_tool_loop_and_citation_check():
    toolbox = FakeToolbox()
    llm = ScriptedLLM([
        LLMReply("", [ToolCall("search_papers", {"query": "degree distribution"}, "c1")]),
        LLMReply("Degree follows a power law [P0]; also [P77]."),
    ])
    answer = Agent(toolbox, llm).run("What is the degree distribution of scale-free networks?")
    assert answer.mode == "llm" and answer.llm_calls == 2
    assert llm.requests[0]["force_tool"] is True                 # the first call must use a tool
    assert [s.name for s in answer.steps] == ["search_papers"]
    assert answer.removed_ids == [77] and [c["paper_id"] for c in answer.cited] == [0]
    tool_message = llm.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool" and tool_message["call_id"] == "c1"


def test_llm_agent_routes_profile_and_recommend_calls():
    toolbox = FakeToolbox()
    llm = ScriptedLLM([
        LLMReply("", [ToolCall("get_profile", {}), ToolCall("recommend", {"mode": "discovery", "k": 99})]),
        LLMReply("Try P3 [P3]."),
    ])
    answer = Agent(toolbox, llm).run("Suggest something new")
    assert [name for name, _ in toolbox.calls] == ["get_profile", "recommend"]
    assert toolbox.calls[1][1]["mode"] == "discovery"
    assert answer.cited[0]["paper_id"] == 3


def test_paper_context_is_citable_even_if_search_misses_it():
    """'Ask about this paper': the open paper's abstract is in the turn and citable, whatever the scope."""
    toolbox = FakeToolbox()
    paper = toolbox.retriever.chunks[1]                          # not in the fake library (papers 0 and 2)
    llm = ScriptedLLM([
        LLMReply("", [ToolCall("search_papers", {"query": paper.title, "scope": "library"})]),
        LLMReply(f"It is about {paper.title.lower()} [P1]."),
    ])
    answer = Agent(toolbox, llm).run("Summarise this paper", context_paper_id=1, context_chunk=paper)
    assert paper.abstract in llm.requests[0]["messages"][-1]["text"]
    assert [c["paper_id"] for c in answer.cited] == [1] and answer.removed_ids == []


def test_tool_budget_is_four_calls():
    toolbox = FakeToolbox()
    call = ToolCall("search_papers", {"query": "networks"})
    llm = ScriptedLLM([LLMReply("", [call, call, call]), LLMReply("", [call, call]), LLMReply("Done [P2].")])
    answer = Agent(toolbox, llm).run("networks?")
    assert len(answer.steps) == MAX_TOOL_CALLS == len(toolbox.calls)
    assert llm.requests[-1]["tools"] is None                      # after the budget, no more tools are offered


def test_refusal_answer_is_not_flagged_uncited():
    llm = ScriptedLLM([LLMReply("", [ToolCall("search_papers", {"query": "mars nitrogen"})]),
                       LLMReply(NOT_IN_SOURCES)])
    answer = Agent(FakeToolbox(), llm).run("Boiling point of nitrogen on Mars?")
    assert answer.refused and not answer.uncited and answer.cited == []


def test_llm_failure_falls_back_to_extractive():
    llm = ScriptedLLM([LLMError("HTTP 429: quota")])
    answer = Agent(FakeToolbox(), llm).run("What is known about the degree distribution power law?")
    assert answer.mode == "extractive" and "429" in answer.fallback_reason
    assert answer.cited and answer.cited[0]["paper_id"] == 0


def test_clean_args_bounds_values():
    assert clean_args("recommend", {"mode": "bogus", "k": 500})["mode"] == "interest"
    assert clean_args("recommend", {"k": 500})["k"] == 10
    assert clean_args("explain", {"paper_id": "P123"}) == {"paper_id": 123}


def test_unknown_tool_becomes_an_error_result():
    llm = ScriptedLLM([LLMReply("", [ToolCall("delete_everything", {})]), LLMReply(NOT_IN_SOURCES)])
    answer = Agent(FakeToolbox(), llm).run("anything")
    assert answer.steps[0].error and "unknown tool" in answer.steps[0].error


# ----------------------------------------------------------------------------- provider
def test_gemini_retries_429_then_parses_tool_call():
    replies = [
        httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED", "details": [
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3s"}]}}),
        httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "get_profile", "args": {}, "id": "x1"}, "thoughtSignature": "sig"}]}}]}),
    ]
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return replies.pop(0)

    sleeps = []
    client = httpx.Client(transport=httpx.MockTransport(handler))
    response = post_with_retries(client, "https://example.test", {"x-goog-api-key": "k"}, {}, sleep=sleeps.append)
    assert response.status_code == 200 and sleeps == [3.5] and len(seen) == 2


def test_gemini_provider_keeps_signature_and_key_in_header(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = request.headers
        captured["url"] = str(request.url)
        return httpx.Response(200, json={"candidates": [{"content": {"role": "model", "parts": [
            {"functionCall": {"name": "get_profile", "args": {}, "id": "x1"}, "thoughtSignature": "sig"}]}}]})

    provider = GeminiProvider("secret-key", "gemini-test", client=httpx.Client(transport=httpx.MockTransport(handler)))
    reply = provider.generate("system", [{"role": "user", "text": "hi"}], tools=None)
    assert reply.tool_calls[0].name == "get_profile"
    assert reply.raw["parts"][0]["thoughtSignature"] == "sig"
    assert captured["headers"]["x-goog-api-key"] == "secret-key" and "secret-key" not in captured["url"]
    contents = GeminiProvider.to_contents([
        {"role": "user", "text": "q"}, {"role": "assistant", "text": "", "raw": reply.raw},
        {"role": "tool", "name": "get_profile", "call_id": "x1", "content": {"a": 1}},
        {"role": "tool", "name": "get_trends", "call_id": "x2", "content": {"b": 2}}])
    assert [c["role"] for c in contents] == ["user", "model", "user"] and len(contents[2]["parts"]) == 2


def test_missing_key_means_extractive_mode():
    assert make_provider("gemini", "m", api_key="") is None
    assert make_provider("none", "m", api_key="x") is None


def test_non_retryable_error_raises(monkeypatch):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(400, json={})))
    with pytest.raises(LLMError):
        post_with_retries(client, "https://example.test", {}, {}, sleep=lambda s: None)
    assert llm_module.MAX_RETRIES == 4
