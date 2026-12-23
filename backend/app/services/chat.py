"""The Assistant on the live API: one ChatService per process, one EngineToolbox per request.

ChatService is created on the first /chat call (not at startup), so the API's start time, memory and
the recommendation path are unchanged for users who never open the Assistant. It builds:
  - the RAG chunks and the BM25 index from the engine's papers, metadata and topics (~3 s, small),
  - the SPECTER2 adhoc_query QueryEncoder, which itself loads on the first question that needs it
    (torch + model: about 370 MB and 5 s once; ~25 ms a question afterwards),
  - the LLM provider from settings (None -> extractive mode). The key stays in this process.

EngineToolbox implements the agent's tools on the EngineService and the user's portal context, so
the Assistant sees exactly what the recommendation pages show (same library, votes, filters).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from backend.app.core.config import get_settings
from engine.agent import Agent, ToolResult
from engine.grounding import format_sources, idf_lookup
from engine.llm import LLMProvider, make_provider
from engine.rag import Chunk, HybridRetriever, QueryEncoder, RetrievalFilters, build_chunks
from engine.reranker import Filters

if TYPE_CHECKING:   # the engine service imports faiss; the chat router must stay cheap to import
    from backend.app.services.engine import EngineService, UserContext

logger = logging.getLogger(__name__)

N_PROFILE_TOPICS = 6
N_TREND_ROWS = 6
TOPIC_RERANK_DEPTH = 50
USUAL_SUBFIELD_SHARE = 0.10


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def plain(value):
    """Make engine evidence JSON-safe (numpy numbers and arrays -> Python)."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return round(float(value), 4)
    return value


class ChatService:
    """Retriever + encoder + LLM, shared by all requests of one API worker."""

    def __init__(self, engine: EngineService, llm: LLMProvider | None = None, use_llm_from_settings: bool = True,
                 dense: bool | None = None) -> None:
        settings = get_settings()
        started = time.perf_counter()
        self.engine = engine
        self.chunks: list[Chunk] = build_chunks(engine.papers, engine.metadata, engine.topics.paper_topic,
                                                engine.topics.topic_names)
        use_dense = settings.assistant_dense_retrieval if dense is None else dense
        self.encoder = QueryEncoder() if use_dense else None
        # Papers keep their stored proximity vectors, NOT the centred copy: centring helps paper-paper
        # similarity but lowered query->paper recall (reports/assistant_encoder_check.json).
        self.retriever = HybridRetriever(self.chunks, engine.embeddings, engine.metadata, self.encoder)
        self.idf = idf_lookup(self.retriever.bm25)
        if llm is None and use_llm_from_settings:
            key = settings.gemini_api_key if settings.llm_provider == "gemini" else settings.groq_api_key
            llm = make_provider(settings.llm_provider, settings.llm_model, key.get_secret_value(),
                                settings.llm_base_url, settings.llm_requests_per_minute)
        self.llm = llm
        self.build_seconds = time.perf_counter() - started
        subfield_names = {}
        for topic_id, name in engine.topics.topic_names.items():
            subfield_names.setdefault(name.lower(), []).append(int(topic_id))
        self.subfield_ids_by_name = subfield_names
        logger.info("assistant ready in %.1f s (%d chunks, llm=%s)", self.build_seconds, len(self.chunks),
                    f"{llm.name}:{llm.model}" if llm else "none (extractive)")

    def status(self) -> dict:
        return {
            "llm": {"provider": self.llm.name, "model": self.llm.model} if self.llm else None,
            "mode": "llm" if self.llm else "extractive",
            "chunks": len(self.chunks),
            "build_seconds": round(self.build_seconds, 2),
            "dense_retrieval": bool(self.encoder and self.encoder.available),
            "encoder_loaded": bool(self.encoder and self.encoder.loaded),
            "encoder_load_seconds": round(self.encoder.load_seconds, 2) if self.encoder and self.encoder.load_seconds else None,
            "encoder_memory_mb": round(self.encoder.memory_mb) if self.encoder and self.encoder.memory_mb else None,
            "encoder_error": self.encoder.error if self.encoder else "disabled",
        }

    def subfield_ids(self, name: str | None) -> list[int] | None:
        """OpenAlex subfield ids for a name: exact, then substring; a field name gives all its subfields."""
        if not name:
            return None
        wanted = name.strip().lower()
        if wanted in self.subfield_ids_by_name:
            return self.subfield_ids_by_name[wanted]
        topics = self.engine.topics
        field_ids = [fid for fid, fname in topics.parent_names.items() if fname.lower() == wanted]
        if field_ids:
            return [tid for tid, parent in topics.topic_parent.items() if parent in field_ids]
        partial = [tid for key, ids in self.subfield_ids_by_name.items() if wanted in key for tid in ids]
        return partial or None

    def agent(self, user: UserContext) -> Agent:
        return Agent(EngineToolbox(self, user), self.llm)


class EngineToolbox:
    """The agent's tools for one user, on the live engine."""

    def __init__(self, service: ChatService, user: UserContext) -> None:
        self.service = service
        self.engine = service.engine
        self.user = user

    # -- helpers for the extractive composer
    def analyzer(self):
        return self.service.retriever.bm25.vectorizer.build_analyzer()

    def idf(self) -> dict[str, float]:
        return self.service.idf

    def chunk(self, paper_id: int) -> Chunk:
        if not 0 <= paper_id < len(self.service.chunks):
            raise LookupError(f"there is no paper P{paper_id}")
        return self.service.chunks[paper_id]

    # -- tools
    def search_papers(self, query: str, year_min: int | None = None, year_max: int | None = None,
                      subfield: str | None = None, scope: str = "all") -> ToolResult:
        if not query:
            raise ValueError("search_papers needs a query")
        subfield_ids = self.service.subfield_ids(subfield)
        if subfield and subfield_ids is None:
            note = f"no subfield named {subfield!r}; searched all subfields"
        else:
            note = None
        only = None
        if scope == "library":
            if len(self.user.library) == 0:
                return ToolResult({"papers": [], "note": "the user's library is empty"}, summary="library is empty")
            only = [int(p) for p in self.user.library]
        filters = RetrievalFilters(year_min=year_min, year_max=year_max, subfield_ids=subfield_ids,
                                   exclude_retracted=True, only_paper_ids=only)
        hits = self.service.retriever.retrieve(query, filters)
        chunks = [hit.chunk for hit in hits]
        content = {"query": query, "scope": scope, "papers": format_sources(chunks)}
        if note:
            content["note"] = note
        where = "your library" if scope == "library" else "the corpus"
        return ToolResult(content, chunks, summary=f"searched {where}: {plural(len(chunks), 'paper')}")

    def recommend(self, mode: str = "interest", strategy: str = "hybrid", k: int = 5,
                  year_min: int | None = None, year_max: int | None = None, topic: str | None = None) -> ToolResult:
        """The recommender's top k; with a topic, the papers about it that the recommender may show.

        With a topic: hybrid retrieval of the topic among the recommendable papers only (never the
        library, removed or downvoted papers, nor their duplicates: engine.candidate_mask); in discovery
        mode the user's usual subfields (>= 10% of the library) are left out. Each paper keeps the
        recommender's own explanation rules for this user and mode.
        """
        if topic:
            return self.recommend_on_topic(topic, mode, strategy, k, year_min, year_max)
        filters = Filters(year_min=year_min, year_max=year_max, exclude_retracted=True)
        items, used_mode = self.engine.recommend(self.user, k=k, strategy=strategy, mode=mode, filters=filters)
        papers, chunks = [], []
        for item in items:
            chunk = self.chunk(item.paper_id)
            reasons = [rule.sentence for rule in self.engine.explain(self.user, item).rules]
            papers.append({"paper_id": item.paper_id, "id": f"P{item.paper_id}", "title": chunk.title,
                           "year": chunk.year, "subfield": chunk.subfield, "reasons": reasons})
            chunks.append(chunk)
        content = {"mode": used_mode, "strategy": strategy, "topic": None, "papers": papers}
        return ToolResult(content, chunks, summary=f"ran the recommender ({used_mode} mode, {plural(len(papers), 'paper')})")

    def usual_subfields(self) -> set[int]:
        """Subfields holding at least 10% of the user's library."""
        topics = self.engine.topics.paper_topic[np.asarray(self.user.library, dtype=np.int64)]
        if len(topics) == 0:
            return set()
        values, counts = np.unique(topics, return_counts=True)
        return {int(v) for v, c in zip(values, counts) if c / len(topics) >= USUAL_SUBFIELD_SHARE}

    def recommend_on_topic(self, topic: str, mode: str, strategy: str, k: int, year_min: int | None,
                           year_max: int | None) -> ToolResult:
        allowed = np.flatnonzero(self.engine.candidate_mask(self.user))
        filters = RetrievalFilters(year_min=year_min, year_max=year_max, exclude_retracted=True,
                                   only_paper_ids=allowed.tolist())
        hits = self.service.retriever.retrieve(topic, filters, k=TOPIC_RERANK_DEPTH)
        usual = self.usual_subfields() if mode == "discovery" else set()
        chosen = [hit.chunk for hit in hits if hit.chunk.subfield_id not in usual][:k]
        explain_mode = mode if mode in ("interest", "diversity", "discovery", "trend") else "interest"
        papers = []
        for chunk in chosen:
            explanation, _ = self.engine.explain_paper(self.user, chunk.paper_id, strategy, explain_mode)
            papers.append({"paper_id": chunk.paper_id, "id": f"P{chunk.paper_id}", "title": chunk.title,
                           "year": chunk.year, "subfield": chunk.subfield,
                           "reasons": [rule.sentence for rule in explanation.rules]})
        note = "papers about the topic that are not in the user's library"
        if usual:
            names = sorted(self.engine.topics.topic_name(t) for t in usual)
            note += f", outside the user's usual subfields ({', '.join(names)})"
        content = {"mode": mode, "strategy": strategy, "topic": topic, "note": note, "papers": papers}
        return ToolResult(content, chosen,
                          summary=f"ran the recommender ({mode} mode, on \u201c{topic}\u201d, {plural(len(papers), 'paper')})")

    def explain(self, paper_id: int) -> ToolResult:
        chunk = self.chunk(paper_id)
        explanation, in_candidates = self.engine.explain_paper(self.user, paper_id)
        total = sum(explanation.components.values())
        shares = {key: round(value / total, 3) if total > 0 else 0.0 for key, value in explanation.components.items()}
        library_ids: list[int] = []
        rules = []
        for rule in explanation.rules:
            evidence = plain(rule.evidence)
            ids = evidence.get("library_paper_ids") or ([evidence["library_paper_id"]] if "library_paper_id" in evidence else [])
            library_ids += [int(i) for i in ids]
            rules.append({"rule": rule.rule_id, "sentence": rule.sentence, "evidence": evidence})
        in_library = bool(np.isin(paper_id, self.user.library))
        evidence_chunks = [self.chunk(i) for i in dict.fromkeys(library_ids)]
        content = {"paper": {"paper_id": paper_id, "id": f"P{paper_id}", "title": chunk.title, "year": chunk.year},
                   "in_library": in_library, "ranked_by_models": in_candidates, "mode": explanation.mode,
                   "rules": rules, "contribution_shares": shares,
                   "evidence_papers": [{"id": f"P{c.paper_id}", "title": c.title} for c in evidence_chunks]}
        return ToolResult(content, [chunk, *evidence_chunks],
                          summary=f"read the explanation of P{paper_id} ({plural(len(rules), 'rule')})")

    def get_profile(self) -> ToolResult:
        profile = self.engine.interest_profile(self.user)
        bubble = profile["bubble"]
        content = {
            "library_size": profile["library_size"],
            "keywords": [k["keyword"] for k in profile["keywords"]],
            "topics": [{"name": t["name"], "field": t["parent_name"], "share": t["share"], "n_papers": t["n_papers"]}
                       for t in profile["topics"][:N_PROFILE_TOPICS]],
            "clusters": [{"share": c["share"], "keywords": c["keywords"]} for c in profile["clusters"]],
            "bubble": {"score": bubble["bubble_score"], "groups_covered": bubble["groups_covered"],
                       "groups_total": bubble["groups_total"], "percentile": bubble["percentile"],
                       "meaning": "1 - normalised entropy over research fields: 0 = spread evenly, 1 = one field"},
        }
        return ToolResult(plain(content), summary=f"read your profile ({profile['library_size']} papers)")

    def get_trends(self, subfield: str | None = None) -> ToolResult:
        payload = self.engine.trend_payload
        if payload is None:
            return ToolResult({"error": "trends need the OpenAlex topic provider"}, summary="no trends available")
        keep = ("name", "parent_name", "n_papers", "trend_score", "growth", "emerging")
        rows = payload["subfields"]
        if subfield:
            ids = set(self.service.subfield_ids(subfield) or [])
            chosen = [row for row in rows if row["id"] in ids]
            summary = f"read the trend of {subfield}"
        else:
            emerging = set(payload["emerging_subfield_ids"])
            chosen = sorted((row for row in rows if row["trend_score"] is not None),
                            key=lambda row: (row["id"] not in emerging, -row["trend_score"]))[:N_TREND_ROWS]
            summary = "read the subfield trends"
        subfields = []
        for row in chosen:
            entry = {key: row.get(key) for key in keep}
            entry["papers_per_year_last5"] = dict(list(row["series"].items())[-5:])
            subfields.append(entry)
        content = {"note": payload["source"], "year_range": payload["year_range"], "subfields": subfields}
        if subfield and not subfields:
            content["error"] = f"no subfield named {subfield!r}"
        return ToolResult(plain(content), summary=summary)


_service_lock = threading.Lock()


def get_chat_service(app) -> ChatService:
    """The process's ChatService, built on first use."""
    with _service_lock:
        service = getattr(app.state, "chat_service", None)
        if service is None:
            service = ChatService(app.state.engine)
            app.state.chat_service = service
        return service
