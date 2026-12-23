"""Grounded generation for the ResearchHub Assistant: the prompt, the citation post-check, the fallback.

The LLM sees only what the tools returned (paper abstracts, rule evidence, profile numbers) and is
told to answer from them alone and to cite every claim as [P<id>]. After generation, post_check()
keeps only citations of papers the tools actually returned in this turn, removes the others, and
flags an answer that cites nothing (unless it is a refusal). The UI receives the answer plus the
cited papers' title, year and authors.

When no LLM is available (no key, quota exhausted, network down) extractive_answer() answers by
quoting the retrieved sentences that share the most (IDF-weighted) words with the question, each
with its citation, so the feature and the tests work offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from engine.rag import Chunk, split_sentences

NOT_IN_SOURCES = "I could not find this in the ResearchHub papers."

SYSTEM_PROMPT = f"""You are the ResearchHub Assistant, a research assistant inside a paper recommender.

Rules (follow all of them):
1. Answer ONLY from the tool results of this conversation: paper abstracts, recommendation evidence,
   the user's profile and trend numbers. Do not use outside knowledge.
2. Cite every claim taken from a paper as [P<id>], e.g. [P1234], right after the claim. Cite only
   ids that appear in the tool results. Use one bracket per paper: [P12][P40], not [P12, P40].
3. If the tool results do not contain the answer, reply exactly: "{NOT_IN_SOURCES}" and, at most,
   one sentence about what the papers do cover.
4. Never invent papers, titles, authors, years, numbers or results.
5. To explain a recommendation, call explain(paper_id) and describe only its rules and its
   contribution shares; do not guess other reasons.
6. Be concise: at most 6 sentences or 5 short bullet points. Write in the language of the question.

The corpus: 16,980 papers saved on CiteULike, half published 2005 or later and 95% by 2010, so
"recent" means year_min 2005 unless the user gives a year. Paper ids are written P<id>.

Tools: call search_papers for questions about research content; set scope="library" when the user
asks about their own library. Call recommend for new papers to read (mode "discovery" for papers
outside the usual topics), explain for "why was this recommended", get_profile for the user's
interests, get_trends for growing subfields. Use at most 4 tool calls."""

CITATION = re.compile(r"\[\s*(P\s*\d+(?:\s*[,;]\s*P?\s*\d+)*)\s*\]")
BARE_ID = re.compile(r"(?<![\[\w])P(\d+)\b(?!\s*[\],;])")      # "P2350" written without brackets
REFUSAL_PATTERNS = [
    re.compile(re.escape(NOT_IN_SOURCES), re.IGNORECASE),
    re.compile(r"\b(could not|couldn't|cannot|can't|did not|didn't|unable to) find\b", re.IGNORECASE),
    re.compile(r"\b(do|does) not (contain|mention|cover|address|discuss)\b", re.IGNORECASE),
    re.compile(r"\bno (information|paper|papers|evidence) (about|on|that|in)\b", re.IGNORECASE),
]


@dataclass
class GroundedAnswer:
    """The checked answer returned to the API."""

    text: str
    cited_ids: list[int]                       # in order of first citation
    removed_ids: list[int] = field(default_factory=list)   # cited but not retrieved: removed
    uncited: bool = False                      # a non-refusal answer that cites no paper
    refused: bool = False


def is_refusal(text: str) -> bool:
    return any(pattern.search(text) for pattern in REFUSAL_PATTERNS)


def parse_ids(group: str) -> list[int]:
    return [int(number) for number in re.findall(r"\d+", group)]


def post_check(text: str, allowed_ids: set[int], require_citation: bool = True) -> GroundedAnswer:
    """Keep citations of allowed papers, drop the others, normalise to [P1][P2], flag uncited answers."""
    cited: list[int] = []
    removed: list[int] = []

    def rewrite(match: re.Match) -> str:
        kept = []
        for paper_id in parse_ids(match.group(1)):
            if paper_id in allowed_ids:
                kept.append(paper_id)
                if paper_id not in cited:
                    cited.append(paper_id)
            elif paper_id not in removed:
                removed.append(paper_id)
        return "".join(f"[P{paper_id}]" for paper_id in kept)

    # A bare "P2350" naming a paper the tools returned is a citation too; any other id stays plain text.
    text = BARE_ID.sub(lambda m: f"[P{m.group(1)}]" if int(m.group(1)) in allowed_ids else m.group(0), text)
    text = re.sub(r"\[P(\d+)\]\s*(?=\[P\1\])", "", text)          # "P12 [P12]" -> one citation
    checked = CITATION.sub(rewrite, text)
    checked = re.sub(r"[ \t]+([.,;:])", r"\1", checked)
    checked = re.sub(r"[ \t]{2,}", " ", checked).strip()
    refused = is_refusal(checked)
    return GroundedAnswer(checked, cited, removed, uncited=require_citation and not cited and not refused,
                          refused=refused)


def format_sources(chunks: list[Chunk], max_words: int = 220) -> list[dict]:
    """The tool-result form of retrieved papers: id, title, year, authors, subfield and abstract."""
    sources = []
    for chunk in chunks:
        words = chunk.abstract.split()
        abstract = " ".join(words[:max_words]) + (" …" if len(words) > max_words else "")
        authors = list(chunk.authors[:4]) + (["et al."] if len(chunk.authors) > 4 else [])
        sources.append({"id": f"P{chunk.paper_id}", "title": chunk.title, "year": chunk.year,
                        "authors": authors, "subfield": chunk.subfield, "abstract": abstract})
    return sources


# --------------------------------------------------------------------------- #
# Extractive fallback
# --------------------------------------------------------------------------- #
@dataclass
class ScoredSentence:
    paper_id: int
    sentence: str
    score: float


def sentence_scores(question_terms: dict[str, float], chunks: list[Chunk], analyzer) -> list[ScoredSentence]:
    """Score every sentence of the retrieved chunks by the IDF weight of the question words it contains."""
    scored = []
    for chunk in chunks:
        for sentence in [chunk.title, *split_sentences(chunk.abstract)]:
            words = set(analyzer(sentence))
            score = sum(weight for term, weight in question_terms.items() if term in words)
            if score > 0:
                scored.append(ScoredSentence(chunk.paper_id, sentence, score))
    return scored


def extractive_answer(question: str, chunks: list[Chunk], analyzer, idf: dict[str, float],
                      max_sentences: int = 3, min_coverage: float = 0.34) -> GroundedAnswer:
    """Quote the best-matching sentences (one per paper) with citations, or refuse.

    analyzer: the BM25 tokenizer; idf: term -> IDF. A sentence must cover at least `min_coverage`
    of the question's IDF mass, otherwise the sources are judged not to contain the answer.
    """
    terms = {term: idf[term] for term in set(analyzer(question)) if term in idf}
    total = sum(terms.values())
    if not chunks or total == 0:
        return GroundedAnswer(NOT_IN_SOURCES, [], refused=True)
    ranked = sorted(sentence_scores(terms, chunks, analyzer), key=lambda s: -s.score)
    picked: list[ScoredSentence] = []
    for candidate in ranked:
        if candidate.score / total < min_coverage:
            break
        if all(candidate.paper_id != p.paper_id for p in picked):
            picked.append(candidate)
        if len(picked) == max_sentences:
            break
    if not picked:
        titles = "; ".join(f"{chunk.title} [P{chunk.paper_id}]" for chunk in chunks[:3])
        return GroundedAnswer(f"{NOT_IN_SOURCES} The closest papers are: {titles}.",
                              [chunk.paper_id for chunk in chunks[:3]], refused=True)
    lines = ["Quoting the most relevant passages (extractive mode, no language model):"]
    lines += [f"- \u201c{p.sentence.rstrip()}\u201d [P{p.paper_id}]" for p in picked]
    return GroundedAnswer("\n".join(lines), [p.paper_id for p in picked])


def idf_lookup(bm25) -> dict[str, float]:
    """term -> IDF from a BM25Index, for the extractive scorer."""
    idf = np.asarray(bm25.idf)
    return {term: float(idf[column]) for term, column in bm25.vocabulary.items()}
