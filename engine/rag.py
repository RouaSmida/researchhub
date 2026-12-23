"""Retrieval for the ResearchHub Assistant: one chunk per paper, BM25 + SPECTER2, fused with RRF.

Chunks
    One chunk per paper: cleaned title + cleaned abstract, with paper id, year, authors and the
    OpenAlex subfield. CiteULike abstracts carry BibTeX leftovers (\\&, {\\textless}I..., \\'a),
    so clean_text() removes them before both indexing and quoting.

Sparse retrieval: BM25 (Okapi, k1 = 1.5, b = 0.75) over word unigrams, computed with a sparse
    term-document matrix (scikit-learn's CountVectorizer), so no new dependency is needed.

Dense retrieval: SPECTER2. The papers keep the vectors already in artifacts/specter2_embeddings.npy
    (base model + PROXIMITY adapter on "title [SEP] abstract"). The question is encoded with the
    ADHOC_QUERY adapter on the same base model: SPECTER2 trained that adapter on short search
    queries against candidates encoded by the proximity adapter, so both vectors live in the same
    space (checked on our corpus by pipeline/check_rag_encoder.py). The encoder needs torch and
    ~0.5 GB of RAM, so QueryEncoder loads it lazily, on the first question, and only the chat
    service creates one: the recommendation path never imports torch.

Fusion: reciprocal rank fusion, score(p) = sum over the two lists of 1 / (60 + rank(p)),
    on the top 100 of each list after the filters, keeping the top 8.

Filters: year range, OpenAlex subfield(s), exclude retracted, and "only these papers" (the
    user's library, for "what does my library say about Y").
"""

from __future__ import annotations

import html
import logging
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

logger = logging.getLogger(__name__)

ADHOC_QUERY_ADAPTER = "allenai/specter2_adhoc_query"
QUERY_MAX_LENGTH = 64            # questions are short; the paper side used 512
TOP_K = 8
CANDIDATE_DEPTH = 100            # each list contributes its top 100 to the fusion
RRF_K = 60                       # the constant of Cormack et al. (2009)
BM25_K1 = 1.5
BM25_B = 0.75


# --------------------------------------------------------------------------- #
# Text cleaning and chunks
# --------------------------------------------------------------------------- #
_LATEX_ACCENT = re.compile(r"\\+[`'^\"~=.uvHcdbk]\s*\{?([A-Za-z])\}?")
_LATEX_FORMAT = re.compile(r"\\+(?:text[a-z]*|emph|math[a-z]*|em|it|bf|rm|sf|tt|cal|left|right)\b\s*")
_LATEX_COMMAND = re.compile(r"\\+([A-Za-z]+)")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]{0,40}>")
_SPACES = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Remove BibTeX / HTML leftovers from a CiteULike title or abstract, keep the words."""
    if not text:
        return ""
    cleaned = text.replace("\\textless", "<").replace("\\textgreater", ">")
    cleaned = re.sub(r"\\+&", "&", cleaned)
    cleaned = re.sub(r"\\+%", "%", cleaned)
    cleaned = _LATEX_ACCENT.sub(r"\1", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _HTML_TAG.sub("", cleaned)
    cleaned = _LATEX_FORMAT.sub("", cleaned)
    cleaned = _LATEX_COMMAND.sub(r"\1", cleaned)          # \tau -> tau, keeps math readable
    cleaned = cleaned.replace("{", "").replace("}", "").replace("\\", "").replace("$", "")
    return _SPACES.sub(" ", cleaned).strip()


def split_sentences(text: str) -> list[str]:
    """Split cleaned text into sentences (a plain rule: end mark followed by space + capital/digit)."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text)
    return [part.strip() for part in parts if len(part.split()) >= 4]


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit: a paper's title and abstract plus what the UI shows next to a citation."""

    paper_id: int
    title: str
    abstract: str
    year: int | None
    authors: tuple[str, ...]
    subfield_id: int
    subfield: str

    @property
    def text(self) -> str:
        return f"{self.title}. {self.abstract}".strip()

    def citation(self) -> dict:
        return {"paper_id": self.paper_id, "title": self.title, "year": self.year,
                "authors": list(self.authors), "subfield": self.subfield}


def build_chunks(papers: pd.DataFrame, metadata: pd.DataFrame | None, paper_topic: np.ndarray,
                 topic_names: dict[int, str]) -> list[Chunk]:
    """One Chunk per paper, in paper_id order (chunk i is paper i)."""
    chunks = []
    for paper_id, title, abstract in zip(papers["paper_id"], papers["title"], papers["abstract"]):
        paper_id = int(paper_id)
        year = None
        authors: tuple[str, ...] = ()
        if metadata is not None:
            row = metadata.loc[paper_id]
            if pd.notna(row["publication_year"]):
                year = int(row["publication_year"])
            names = row["author_names"]
            if names is not None and not (isinstance(names, float) and np.isnan(names)):
                authors = tuple(str(name) for name in names)
        topic = int(paper_topic[paper_id])
        chunks.append(Chunk(paper_id, clean_text(title), clean_text(abstract), year, authors, topic,
                            topic_names.get(topic, "")))
    return chunks


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
class BM25Index:
    """Okapi BM25 over a sparse term-document matrix."""

    def __init__(self, texts: list[str], k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.vectorizer = CountVectorizer(lowercase=True, stop_words="english",
                                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b")
        counts = self.vectorizer.fit_transform(texts).tocsc().astype(np.float32)
        n_docs = counts.shape[0]
        doc_lengths = np.asarray(counts.sum(axis=1)).ravel()
        document_frequency = np.diff(counts.indptr)
        self.idf = np.log(1.0 + (n_docs - document_frequency + 0.5) / (document_frequency + 0.5)).astype(np.float32)
        # Pre-compute the saturated term weight of every (doc, term) cell once.
        counts = counts.tocoo()
        norm = k1 * (1 - b + b * doc_lengths[counts.row] / doc_lengths.mean())
        weights = counts.data * (k1 + 1) / (counts.data + norm)
        self.weights = sparse.csc_matrix((weights.astype(np.float32), (counts.row, counts.col)), shape=counts.shape)
        self.vocabulary = self.vectorizer.vocabulary_

    def query_terms(self, query: str) -> list[int]:
        analyzer = self.vectorizer.build_analyzer()
        return sorted({self.vocabulary[t] for t in analyzer(query) if t in self.vocabulary})

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for the query (zeros when no query term is known)."""
        terms = self.query_terms(query)
        if not terms:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        return np.asarray(self.weights[:, terms] @ self.idf[terms]).ravel()


# --------------------------------------------------------------------------- #
# Dense query encoder (lazy)
# --------------------------------------------------------------------------- #
class QueryEncoder:
    """SPECTER2 base + adhoc_query adapter, loaded on the first encode() call.

    Records load_seconds (first-call latency) and memory_mb (RSS delta of the load) so the chat
    service can report what the lazy load cost. available is False when torch / adapters are not
    installed: retrieval then falls back to BM25 alone.
    """

    def __init__(self) -> None:
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()
        self.load_seconds: float | None = None
        self.memory_mb: float | None = None
        self.error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def available(self) -> bool:
        if self.error is not None:
            return False
        try:
            import adapters  # noqa: F401
            import torch  # noqa: F401
        except ImportError as missing:
            self.error = f"dense retrieval off: {missing.name} not installed"
            return False
        return True

    def _load(self) -> None:
        import psutil
        import torch
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer

        from engine.content_semantic import BASE_MODEL

        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        rss_before = psutil.Process().memory_info().rss
        started = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        model = AutoAdapterModel.from_pretrained(BASE_MODEL)
        model.load_adapter(ADHOC_QUERY_ADAPTER, source="hf", load_as="adhoc_query", set_active=True)
        model.eval()
        self._model = model
        self._encode_now("warm-up")
        self.load_seconds = time.perf_counter() - started
        self.memory_mb = (psutil.Process().memory_info().rss - rss_before) / 2**20
        logger.info("adhoc_query encoder loaded in %.1f s, +%.0f MB RSS", self.load_seconds, self.memory_mb)

    def _encode_now(self, query: str) -> np.ndarray:
        import torch

        with torch.inference_mode():
            inputs = self._tokenizer([query], padding=True, truncation=True, max_length=QUERY_MAX_LENGTH,
                                     return_tensors="pt", return_token_type_ids=False)
            cls = self._model(**inputs).last_hidden_state[:, 0, :]
            return torch.nn.functional.normalize(cls, dim=1).numpy()[0].astype(np.float32)

    def encode(self, query: str) -> np.ndarray | None:
        """L2-normalised query vector, or None when dense retrieval is unavailable."""
        if not self.available:
            return None
        with self._lock:
            if self._model is None:
                try:
                    self._load()
                except Exception as failure:  # model download or load failed: keep BM25 working
                    self.error = f"dense retrieval off: {failure}"
                    logger.warning(self.error)
                    return None
            return self._encode_now(query)


# --------------------------------------------------------------------------- #
# Hybrid retrieval
# --------------------------------------------------------------------------- #
@dataclass
class RetrievalFilters:
    """What the user (or the agent) restricts retrieval to; None / empty means no restriction."""

    year_min: int | None = None
    year_max: int | None = None
    subfield_ids: list[int] | None = None
    exclude_retracted: bool = True
    only_paper_ids: list[int] | None = None       # e.g. the user's library
    exclude_paper_ids: list[int] = field(default_factory=list)


@dataclass
class Hit:
    """One retrieved paper with its rank in each list (None = not in that list's top 100)."""

    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


def top_indices(scores: np.ndarray, mask: np.ndarray, depth: int) -> np.ndarray:
    """Indices of the `depth` best scores among masked documents, best first (positive scores only)."""
    candidates = np.flatnonzero(mask & (scores > 0)) if scores.min() >= 0 else np.flatnonzero(mask)
    if len(candidates) == 0:
        return candidates
    if len(candidates) > depth:
        part = np.argpartition(-scores[candidates], depth - 1)[:depth]
        candidates = candidates[part]
    return candidates[np.argsort(-scores[candidates], kind="stable")]


def reciprocal_rank_fusion(rankings: list[np.ndarray], k: int = RRF_K) -> dict[int, float]:
    """RRF: each list gives 1 / (k + rank) to each of its items (rank starts at 1)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[int(item)] = fused.get(int(item), 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    """BM25 + SPECTER2 (adhoc_query vs proximity paper vectors) with RRF."""

    def __init__(self, chunks: list[Chunk], paper_vectors: np.ndarray, metadata: pd.DataFrame | None,
                 encoder: QueryEncoder | None = None) -> None:
        self.chunks = chunks
        self.paper_vectors = paper_vectors
        self.bm25 = BM25Index([chunk.text for chunk in chunks])
        self.encoder = encoder
        self.years = np.array([chunk.year if chunk.year is not None else -1 for chunk in chunks])
        self.subfields = np.array([chunk.subfield_id for chunk in chunks])
        retracted = np.zeros(len(chunks), dtype=bool)
        if metadata is not None and "is_retracted" in metadata:
            retracted = metadata["is_retracted"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        self.retracted = retracted

    def mask(self, filters: RetrievalFilters) -> np.ndarray:
        """Boolean mask of papers allowed by the filters (unknown years pass a year filter)."""
        keep = np.ones(len(self.chunks), dtype=bool)
        known_year = self.years >= 0
        if filters.year_min is not None:
            keep &= ~known_year | (self.years >= filters.year_min)
        if filters.year_max is not None:
            keep &= ~known_year | (self.years <= filters.year_max)
        if filters.subfield_ids:
            keep &= np.isin(self.subfields, filters.subfield_ids)
        if filters.exclude_retracted:
            keep &= ~self.retracted
        if filters.only_paper_ids is not None:
            only = np.zeros(len(self.chunks), dtype=bool)
            only[np.asarray(filters.only_paper_ids, dtype=np.int64)] = True
            keep &= only
        if filters.exclude_paper_ids:
            keep[np.asarray(filters.exclude_paper_ids, dtype=np.int64)] = False
        return keep

    def bm25_ranking(self, query: str, mask: np.ndarray, depth: int = CANDIDATE_DEPTH) -> np.ndarray:
        return top_indices(self.bm25.scores(query), mask, depth)

    def dense_ranking(self, query: str, mask: np.ndarray, depth: int = CANDIDATE_DEPTH) -> np.ndarray | None:
        if self.encoder is None:
            return None
        vector = self.encoder.encode(query)
        if vector is None:
            return None
        return top_indices(self.paper_vectors @ vector, mask, depth)

    def retrieve(self, query: str, filters: RetrievalFilters | None = None, k: int = TOP_K,
                 method: str = "hybrid") -> list[Hit]:
        """Top-k papers for the query. method: hybrid | bm25 | dense (dense falls back to BM25)."""
        mask = self.mask(filters or RetrievalFilters())
        bm25 = self.bm25_ranking(query, mask) if method in ("hybrid", "bm25") else None
        dense = self.dense_ranking(query, mask) if method in ("hybrid", "dense") else None
        if bm25 is None and dense is None:
            bm25 = self.bm25_ranking(query, mask)
        rankings = [ranking for ranking in (bm25, dense) if ranking is not None]
        fused = reciprocal_rank_fusion(rankings)
        best = sorted(fused, key=lambda item: (-fused[item], item))[:k]
        bm25_positions = {int(item): rank for rank, item in enumerate(bm25, 1)} if bm25 is not None else {}
        dense_positions = {int(item): rank for rank, item in enumerate(dense, 1)} if dense is not None else {}
        return [Hit(self.chunks[item], fused[item], bm25_positions.get(item), dense_positions.get(item))
                for item in best]

    def dense_active(self) -> bool:
        return self.encoder is not None and self.encoder.available
