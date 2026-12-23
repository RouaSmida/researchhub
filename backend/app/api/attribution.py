"""GET /explanations/{paper_id}/attribution: the words of a paper that drove its semantic match
with the user's closest library paper (Integrated Gradients on SPECTER2, engine/attribution.py);
GET /xai/attribution/status: whether this worker has loaded the model, and what it cost.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel

from backend.app.api.deps import DbSession, Engine, get_paper_or_404
from backend.app.api.recommendations import engine_paper_or_404
from backend.app.api.schemas import EvidencePaper
from backend.app.core.limiter import SENSITIVE_LIMIT, limiter
from backend.app.core.security import CurrentUser
from backend.app.services.attribution import closest_library_paper, get_attribution_service, utf16_offset
from backend.app.services.library import user_context

router = APIRouter(tags=["explanations"])

TOP_WORDS_SHOWN = 15
METHOD = ("Integrated Gradients on the SPECTER2 input embeddings: how much each word raised the "
          "similarity to your closest library paper, compared with the paper with its words blanked out.")


class AttributedWord(BaseModel):
    text: str
    segment: str        # "title" or "abstract"
    start: int          # UTF-16 offsets in that segment (JavaScript string indices)
    end: int
    weight: float       # attribution / the largest attribution, in (0, 1]


class AttributionOut(BaseModel):
    paper_id: int
    library_paper: EvidencePaper | None
    similarity: float | None
    words: list[AttributedWord]
    cached: bool
    seconds: float | None
    ig_delta: float | None
    method: str
    note: str | None = None


class AttributionStatusOut(BaseModel):
    loaded: bool
    load_seconds: float | None
    memory_mb: float | None
    steps: int


@router.get("/explanations/{paper_id}/attribution", response_model=AttributionOut)
@limiter.limit(SENSITIVE_LIMIT)
def attribution(request: Request, paper_id: int, user: CurrentUser, db: DbSession, engine: Engine):
    """Top words of the paper's title and abstract by attribution, weighted 0-1 for highlighting.

    The first request for a pair computes it (a few seconds, the model loads once per worker);
    later requests read the token_attributions cache.
    """
    engine_paper_or_404(db, engine, paper_id)
    paper = get_paper_or_404(db, paper_id)
    context = user_context(db, user, engine)
    closest = closest_library_paper(engine, context.library, paper_id)
    if closest is None or not paper.abstract:
        note = ("Save papers to your library to see which words drive the match." if closest is None
                else "This paper has no abstract in the dataset.")
        return AttributionOut(paper_id=paper_id, library_paper=None, similarity=None, words=[], cached=False,
                              seconds=None, ig_delta=None, method=METHOD, note=note)
    library_paper_id, _ = closest
    library_paper = get_paper_or_404(db, library_paper_id)
    service = get_attribution_service(request.app)
    result, cached = service.get(db, paper_id, library_paper_id, paper.title, paper.abstract)
    top = result.top(TOP_WORDS_SHOWN)
    largest = top[0].score if top else 1.0
    texts = {"title": paper.title, "abstract": paper.abstract}
    words = [AttributedWord(text=word.text, segment=word.segment,
                            start=utf16_offset(texts[word.segment], word.start),
                            end=utf16_offset(texts[word.segment], word.end),
                            weight=round(word.score / largest, 3)) for word in top]
    return AttributionOut(paper_id=paper_id, library_paper=EvidencePaper(id=library_paper_id, title=library_paper.title),
                          similarity=result.similarity, words=words, cached=cached, seconds=result.seconds,
                          ig_delta=result.delta, method=METHOD,
                          note="Only the first 512 tokens were read." if result.truncated else None)


@router.get("/xai/attribution/status", response_model=AttributionStatusOut)
def attribution_status(request: Request, user: CurrentUser):
    """This worker's attribution model: loaded or not, load time and memory."""
    return AttributionStatusOut(**get_attribution_service(request.app).status())
