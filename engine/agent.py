"""The ResearchHub Assistant agent: a tool-calling loop over the engine (at most 4 tool calls a turn).

    question --> LLM (with tool specs) --> tool call? --yes--> Toolbox --> result --> LLM ...
                                        \\--no--> answer --> post_check (citations) --> AgentAnswer

Tools (implemented by backend/app/services/chat.py on the live engine and database)
    search_papers(query, year_min, year_max, subfield, scope)   hybrid RAG retrieval, top 8
    recommend(mode, strategy, k, year_min, year_max, topic)      the recommender, with its modes
    explain(paper_id)                                            rule evidence + contribution shares
    get_profile()                                                keywords, topics, Bubble Meter
    get_trends(subfield)                                         subfield growth from trends.json

Every paper a tool returns becomes citable in this turn; post_check() removes any other citation.
Each tool call is logged (name, arguments, duration) and returned as a step for the UI.

Without an LLM, or when the LLM fails mid-turn, route() picks the tools with keyword rules and the
answer is composed from their results (extractive mode), so the assistant still works offline.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Protocol

from engine.grounding import (
    NOT_IN_SOURCES, SYSTEM_PROMPT, GroundedAnswer, extractive_answer, post_check,
)
from engine.llm import LLMError, LLMProvider, ToolSpec
from engine.rag import Chunk, split_sentences

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS = 4
HISTORY_TURNS = 3
MODES = ["interest", "diversity", "discovery", "trend"]
STRATEGIES = ["hybrid", "tfidf", "specter2", "itemknn", "als"]

TOOL_SPECS = [
    ToolSpec("search_papers",
             "Hybrid search (BM25 + SPECTER2) over the abstracts of the 16,980 ResearchHub papers. Returns "
             "the 8 best papers with id, title, year, authors, subfield and abstract.",
             {"type": "object", "properties": {
                 "query": {"type": "string", "description": "what to look for, in a few words"},
                 "year_min": {"type": "integer"}, "year_max": {"type": "integer"},
                 "subfield": {"type": "string", "description": "an OpenAlex subfield name, e.g. 'Molecular Biology'"},
                 "scope": {"type": "string", "enum": ["all", "library"],
                           "description": "'library' searches only the user's own library"}},
              "required": ["query"]}),
    ToolSpec("recommend",
             "Recommend papers to the user with the ResearchHub recommender. mode 'discovery' finds papers "
             "outside the user's usual topics, 'trend' favours growing subfields, 'diversity' varies topics. "
             "With a topic, the recommender's top 50 are re-ranked by relevance to that topic.",
             {"type": "object", "properties": {
                 "mode": {"type": "string", "enum": MODES},
                 "strategy": {"type": "string", "enum": STRATEGIES},
                 "k": {"type": "integer", "description": "how many papers, 1-10"},
                 "year_min": {"type": "integer"}, "year_max": {"type": "integer"},
                 "topic": {"type": "string", "description": "optional: keep recommendations about this topic"}}}),
    ToolSpec("explain",
             "Why a paper is (or would be) recommended to the user: the rule-based evidence (keywords, similar "
             "papers in the library, co-saving community, citations, same author, trend, discovery) and the "
             "contribution share of each model in the hybrid score.",
             {"type": "object", "properties": {"paper_id": {"type": "integer", "description": "the number in P<id>"}},
              "required": ["paper_id"]}),
    ToolSpec("get_profile",
             "The user's research profile from their library: top keywords, OpenAlex topics with shares, "
             "interest clusters and the Bubble Meter (how concentrated the library is).",
             {"type": "object", "properties": {}}),
    ToolSpec("get_trends",
             "Growth of OpenAlex subfields among the papers by publication year (trend score, growth). "
             "Without a subfield: the emerging subfields.",
             {"type": "object", "properties": {"subfield": {"type": "string"}}}),
]
TOOL_NAMES = {spec.name for spec in TOOL_SPECS}


@dataclass
class ToolResult:
    """What a tool returns: content for the LLM, citable papers, and a one-line summary for the UI."""

    content: dict
    citable: list[Chunk] = field(default_factory=list)
    summary: str = ""


class Toolbox(Protocol):
    def search_papers(self, query: str, year_min: int | None = None, year_max: int | None = None,
                      subfield: str | None = None, scope: str = "all") -> ToolResult: ...

    def recommend(self, mode: str = "interest", strategy: str = "hybrid", k: int = 5,
                  year_min: int | None = None, year_max: int | None = None, topic: str | None = None) -> ToolResult: ...

    def explain(self, paper_id: int) -> ToolResult: ...

    def get_profile(self) -> ToolResult: ...

    def get_trends(self, subfield: str | None = None) -> ToolResult: ...

    # used by the extractive composer
    def analyzer(self): ...

    def idf(self) -> dict[str, float]: ...


@dataclass
class ToolStep:
    name: str
    args: dict
    summary: str
    milliseconds: float
    error: str | None = None


@dataclass
class AgentAnswer:
    text: str
    cited: list[dict]                       # [{paper_id, title, year, authors, subfield}]
    steps: list[ToolStep]
    mode: str                               # "llm" or "extractive"
    refused: bool = False
    uncited: bool = False
    removed_ids: list[int] = field(default_factory=list)
    fallback_reason: str | None = None
    llm_calls: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Tool execution
# --------------------------------------------------------------------------- #
def clean_args(name: str, args: dict) -> dict:
    """Keep only known arguments with sane values (the model may send extras or out-of-range values)."""
    def as_int(value):
        try:
            return int(value) if value is not None and value != "" else None
        except (TypeError, ValueError):
            return None

    if name == "search_papers":
        return {"query": str(args.get("query") or "").strip()[:300], "year_min": as_int(args.get("year_min")),
                "year_max": as_int(args.get("year_max")), "subfield": args.get("subfield") or None,
                "scope": "library" if args.get("scope") == "library" else "all"}
    if name == "recommend":
        k = as_int(args.get("k")) or 5
        return {"mode": args.get("mode") if args.get("mode") in MODES else "interest",
                "strategy": args.get("strategy") if args.get("strategy") in STRATEGIES else "hybrid",
                "k": max(1, min(10, k)), "year_min": as_int(args.get("year_min")), "year_max": as_int(args.get("year_max")),
                "topic": str(args.get("topic") or "").strip()[:200] or None}
    if name == "explain":
        raw = args.get("paper_id")
        if isinstance(raw, str):
            raw = re.sub(r"\D", "", raw)
        return {"paper_id": as_int(raw)}
    if name == "get_trends":
        return {"subfield": args.get("subfield") or None}
    return {}


def run_tool(toolbox: Toolbox, name: str, args: dict) -> tuple[ToolResult, ToolStep]:
    """Execute one tool call, log it, and turn failures into a result the model can read."""
    started = time.perf_counter()
    error = None
    try:
        if name not in TOOL_NAMES:
            raise ValueError(f"unknown tool {name}")
        if name == "explain" and args.get("paper_id") is None:
            raise ValueError("explain needs a paper_id")
        result = getattr(toolbox, name)(**args)
    except (ValueError, KeyError, LookupError) as failure:
        error = str(failure)
        result = ToolResult({"error": error}, summary=f"{name} failed")
    milliseconds = (time.perf_counter() - started) * 1000
    logger.info("assistant tool %s args=%s -> %s (%.0f ms)", name, args, result.summary, milliseconds)
    return result, ToolStep(name, args, result.summary, round(milliseconds, 1), error)


# --------------------------------------------------------------------------- #
# Keyword router (extractive mode)
# --------------------------------------------------------------------------- #
PAPER_REF = re.compile(r"\bP\s?(\d{1,6})\b")
WHY_RECOMMENDED = re.compile(r"\bwhy\b.*\b(recommend|suggest|shown|show)", re.IGNORECASE)
PROFILE = re.compile(r"\bmy (main |research |core )*(interests?|profile|research areas?|fields?)\b"
                     r"|\bwhat (do|does) (i|my library) (work on|research|focus on)\b|\bbubble\b", re.IGNORECASE)
LIBRARY = re.compile(r"\bmy (library|papers|saved)\b", re.IGNORECASE)
RECOMMEND = re.compile(r"\b(recommend|suggest|find|show)\b.*\b(new|recent|outside|beyond|unusual|read next|for me)\b"
                       r"|\boutside my\b", re.IGNORECASE)
DISCOVERY = re.compile(r"\b(outside|beyond|unusual|different|new to me|other than)\b", re.IGNORECASE)
TRENDS = re.compile(r"\b(trend|trending|growing|emerging|hot)\b", re.IGNORECASE)
RECENT = re.compile(r"\brecent\b", re.IGNORECASE)
TOP_RECOMMENDATION = re.compile(r"\b(top|first|best)\b.*\brecommend", re.IGNORECASE)
THIS_PAPER = re.compile(r"\b(this|the) (paper|article|abstract)\b", re.IGNORECASE)
SUMMARY = re.compile(r"\b(summari[sz]e|summary|about|main (idea|finding|result)s?|key points?)\b", re.IGNORECASE)
SINCE = re.compile(r"\b(?:since|after|from)\s+((?:19|20)\d{2})\b", re.IGNORECASE)
STOP_PHRASES = re.compile(r"\b(summari[sz]e|what( (does|do|did|is|are))?|(is|are) known|says?|said|about|tell me|my library|"
                          r"in my|papers? (on|about)|find|recent|outside my usual topics|please|the literature)\b",
                          re.IGNORECASE)
TOPIC_OF_REQUEST = re.compile(r"\b(?:on|about|in)\s+(.+?)(?:\s+(?:outside|beyond|since|after|from|that|which)\b|[?.]|$)",
                              re.IGNORECASE)


def route(question: str, context_paper_id: int | None = None, context_title: str | None = None) -> list[tuple[str, dict]]:
    """Tool calls chosen by keyword rules, for extractive mode (no LLM).

    context_paper_id / context_title: the paper the user is looking at ("Ask about this paper").
    """
    reference = PAPER_REF.search(question)
    paper_id = int(reference.group(1)) if reference else context_paper_id
    since = SINCE.search(question)
    year_min = int(since.group(1)) if since else (2005 if RECENT.search(question) else None)
    if WHY_RECOMMENDED.search(question):
        if paper_id is not None:
            return [("explain", {"paper_id": paper_id})]
        if TOP_RECOMMENDATION.search(question):
            return [("recommend", {"mode": "interest", "strategy": "hybrid", "k": 1, "year_min": None, "year_max": None,
                                   "topic": None}), ("explain", {"paper_id": None})]
        return [("search_papers", {"query": question, "year_min": None, "year_max": None, "subfield": None,
                                   "scope": "all"}), ("explain", {"paper_id": None})]
    if context_title and THIS_PAPER.search(question) and SUMMARY.search(question):
        return [("search_papers", {"query": context_title, "year_min": None, "year_max": None, "subfield": None,
                                   "scope": "all"})]
    if RECOMMEND.search(question) and not LIBRARY.search(question):
        mode = "discovery" if DISCOVERY.search(question) else "interest"
        topic = TOPIC_OF_REQUEST.search(question)
        return [("recommend", {"mode": mode, "strategy": "hybrid", "k": 5, "year_min": year_min, "year_max": None,
                               "topic": topic.group(1).strip() if topic else None})]
    if PROFILE.search(question) and not LIBRARY.search(question):
        return [("get_profile", {})]
    if TRENDS.search(question):
        return [("get_trends", {"subfield": None})]
    query = " ".join(STOP_PHRASES.sub(" ", question).strip(" ?.").split()) or question
    scope = "library" if LIBRARY.search(question) else "all"
    return [("search_papers", {"query": query, "year_min": year_min, "year_max": None, "subfield": None,
                               "scope": scope})]


def compose_extractive(question: str, toolbox: Toolbox, results: list[tuple[str, ToolResult]],
                       focus_paper_id: int | None = None) -> GroundedAnswer:
    """An answer built only from the tool results, without a language model."""
    if not results:
        return GroundedAnswer(NOT_IN_SOURCES, [], refused=True)
    name, result = results[-1]
    content = result.content
    if "error" in content:
        return GroundedAnswer(f"{NOT_IN_SOURCES} ({content['error']})", [], refused=True)
    focus = next((chunk for chunk in result.citable if chunk.paper_id == focus_paper_id), None)
    if name == "search_papers" and focus is not None and THIS_PAPER.search(question):
        sentences = split_sentences(focus.abstract)[:3]
        if not sentences:
            return GroundedAnswer(f"{NOT_IN_SOURCES} This paper has no abstract in the dataset.", [], refused=True)
        lines = [f"From the abstract of {focus.title} (extractive mode, no language model):"]
        lines += [f"- \u201c{sentence}\u201d [P{focus.paper_id}]" for sentence in sentences]
        return GroundedAnswer("\n".join(lines), [focus.paper_id])
    if name == "search_papers":
        return extractive_answer(content.get("query") or question, result.citable, toolbox.analyzer(), toolbox.idf())
    if name == "explain":
        paper = content["paper"]
        lines = [f"{paper['title']} [P{paper['paper_id']}] is recommended to you for these reasons:"]
        lines += [f"- {rule['sentence']}" for rule in content["rules"]] or ["- No rule fired for this paper."]
        shares = ", ".join(f"{model} {share:.0%}" for model, share in content["contribution_shares"].items() if share > 0)
        if shares:
            lines.append(f"Contribution to the hybrid score: {shares}.")
        return GroundedAnswer("\n".join(lines), [paper["paper_id"]])
    if name == "recommend":
        about = f" about {content['topic']}" if content.get("topic") else ""
        lines = [f"Recommendations in {content['mode']} mode{about}:"]
        if not content["papers"]:
            return GroundedAnswer(f"The recommender found no paper{about} with these filters.", [], refused=True)
        for item in content["papers"]:
            reason = item["reasons"][0] if item["reasons"] else ""
            lines.append(f"- {item['title']} ({item['year']}) [P{item['paper_id']}]" + (f": {reason}" if reason else ""))
        return GroundedAnswer("\n".join(lines), [item["paper_id"] for item in content["papers"]])
    if name == "get_profile":
        topics = ", ".join(f"{t['name']} ({t['share']:.0%})" for t in content["topics"][:4])
        keywords = ", ".join(content["keywords"][:8])
        bubble = content["bubble"]
        text = (f"Your library has {content['library_size']} papers. Main topics: {topics or 'none yet'}. "
                f"Top keywords: {keywords or 'none yet'}.")
        if bubble.get("score") is not None:
            text += (f" Bubble Meter: {bubble['score']:.2f} (0 = spread evenly, 1 = one area only); "
                     f"your reading covers {bubble['groups_covered']} of {bubble['groups_total']} research fields.")
        return GroundedAnswer(text, [], refused=False)
    if name == "get_trends":
        rows = "; ".join(f"{row['name']} (trend score {row['trend_score']})" for row in content["subfields"][:5])
        return GroundedAnswer(f"Growing subfields by publication year: {rows}.", [])
    return GroundedAnswer(NOT_IN_SOURCES, [], refused=True)


# --------------------------------------------------------------------------- #
# The agent
# --------------------------------------------------------------------------- #
class Agent:
    """One conversation turn: tool loop with an LLM, or the keyword router without one."""

    def __init__(self, toolbox: Toolbox, llm: LLMProvider | None, max_tool_calls: int = MAX_TOOL_CALLS) -> None:
        self.toolbox = toolbox
        self.llm = llm
        self.max_tool_calls = max_tool_calls

    def run(self, question: str, history: list[dict] | None = None, context_paper_id: int | None = None,
            context_note: str = "", context_title: str | None = None,
            context_chunk: Chunk | None = None) -> AgentAnswer:
        """Answer one question.

        context_chunk: the paper the user is looking at ("Ask about this paper"). In LLM mode its title
        and abstract go into the turn and it is citable, so "this paper" is answerable whatever
        search scope the model picks.
        """
        started = time.perf_counter()
        if self.llm is not None:
            try:
                answer = self.run_llm(question, history or [], context_note, context_chunk)
                answer.seconds = round(time.perf_counter() - started, 3)
                return answer
            except LLMError as failure:
                logger.warning("assistant LLM failed, extractive fallback: %s", failure)
                answer = self.run_extractive(question, context_paper_id, context_title)
                answer.fallback_reason = str(failure)[:200]
                answer.seconds = round(time.perf_counter() - started, 3)
                return answer
        answer = self.run_extractive(question, context_paper_id, context_title)
        answer.fallback_reason = "no LLM configured"
        answer.seconds = round(time.perf_counter() - started, 3)
        return answer

    def run_extractive(self, question: str, context_paper_id: int | None,
                       context_title: str | None = None) -> AgentAnswer:
        steps: list[ToolStep] = []
        results: list[tuple[str, ToolResult]] = []
        citable: dict[int, Chunk] = {}
        for name, args in route(question, context_paper_id, context_title)[: self.max_tool_calls]:
            if name == "explain" and args.get("paper_id") is None:
                found = results[-1][1].citable if results else []
                if not found:
                    break
                args = {"paper_id": found[0].paper_id}
            result, step = run_tool(self.toolbox, name, args)
            steps.append(step)
            results.append((name, result))
            citable.update({chunk.paper_id: chunk for chunk in result.citable})
        grounded = compose_extractive(question, self.toolbox, results, focus_paper_id=context_paper_id)
        return self.finish(grounded, citable, steps, "extractive", llm_calls=0)

    def run_llm(self, question: str, history: list[dict], context_note: str,
                context_chunk: Chunk | None = None) -> AgentAnswer:
        messages = [{"role": m["role"], "text": m["text"]} for m in history[-2 * HISTORY_TURNS:]]
        citable: dict[int, Chunk] = {}
        if context_chunk is not None:
            citable[context_chunk.paper_id] = context_chunk
            context_note = (f"{context_note}\nIts abstract (a source you may cite as [P{context_chunk.paper_id}]): "
                            f"{context_chunk.abstract}").strip()
        messages.append({"role": "user", "text": f"{context_note}\n\n{question}".strip()})
        steps: list[ToolStep] = []
        calls = 0
        llm_calls = 0
        while True:
            tools = TOOL_SPECS if calls < self.max_tool_calls else None
            reply = self.llm.generate(SYSTEM_PROMPT, messages, tools, force_tool=(calls == 0))
            llm_calls += 1
            if not reply.tool_calls or tools is None:
                break
            messages.append({"role": "assistant", "text": reply.text, "tool_calls": reply.tool_calls, "raw": reply.raw})
            for call in reply.tool_calls:
                if calls >= self.max_tool_calls:
                    content = {"error": f"tool budget of {self.max_tool_calls} calls used; answer now"}
                    messages.append({"role": "tool", "name": call.name, "call_id": call.call_id, "content": content})
                    continue
                args = clean_args(call.name, call.args)
                result, step = run_tool(self.toolbox, call.name, args)
                calls += 1
                steps.append(step)
                citable.update({chunk.paper_id: chunk for chunk in result.citable})
                messages.append({"role": "tool", "name": call.name, "call_id": call.call_id, "content": result.content})
        text = reply.text or NOT_IN_SOURCES
        needs_citation = context_chunk is not None or any(step.name in ("search_papers", "recommend", "explain")
                                                          for step in steps)
        grounded = post_check(text, set(citable), require_citation=needs_citation)
        return self.finish(grounded, citable, steps, "llm", llm_calls)

    @staticmethod
    def finish(grounded: GroundedAnswer, citable: dict[int, Chunk], steps: list[ToolStep], mode: str,
               llm_calls: int) -> AgentAnswer:
        cited = [citable[paper_id].citation() for paper_id in grounded.cited_ids if paper_id in citable]
        return AgentAnswer(grounded.text, cited, steps, mode, grounded.refused, grounded.uncited,
                           grounded.removed_ids, llm_calls=llm_calls)
