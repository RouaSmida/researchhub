"""GET /papers/search, /papers/{id}, /papers/{id}/similar, /papers/{id}/citations; POST /papers/import (501 for now)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import StringConstraints
from sqlalchemy import func, or_, select
from sqlalchemy.orm import aliased

from backend.app.api.deps import DbSession, Engine, get_paper_or_404, paper_briefs
from backend.app.api.schemas import CitationsOut, PaperDetail, SearchOut, SimilarOut, SimilarPaper, TagCount
from backend.app.core.security import CurrentUser
from backend.app.db.models import Author, Paper, PaperAuthor, PaperTag, Tag, TaxonomyNode, UserTag
from backend.app.services.library import latest_votes, library_ids

Keyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]

router = APIRouter(prefix="/papers", tags=["papers"])


def tagged_with(tag: str):
    """Condition: the paper carries this tag, in CiteULike-a or added in the portal.

    Case, hyphens and underscores are ignored: "social networks" finds social-networks.
    """
    wanted = " ".join(tag.lower().replace("-", " ").replace("_", " ").split())
    dataset = select(PaperTag.paper_id).join(Tag, Tag.id == PaperTag.tag_id).where(Tag.search_name == wanted)
    portal = select(UserTag.paper_id).where(func.translate(UserTag.tag, "-_", "  ") == wanted)
    return or_(Paper.id.in_(dataset), Paper.id.in_(portal))


@router.get("/search", response_model=SearchOut)
def search(
    user: CurrentUser,
    db: DbSession,
    engine: Engine,
    q: Annotated[str | None, Query(max_length=200, description="Words or phrases; supports \"quotes\", OR, -not")] = None,
    year_from: int | None = None,
    year_to: int | None = None,
    type: Annotated[str | None, Query(description="doc_type, e.g. article (OpenAlex)")] = None,
    field: Annotated[int | None, Query(description="taxonomy node id (a field or a subfield)")] = None,
    tag: Annotated[list[str] | None, Query(description="tag name; repeat the parameter to require several")] = None,
    keyword: Annotated[list[Keyword] | None, Query(description="a tag, or a phrase of the title/abstract; repeat to require several")] = None,
    title: Annotated[str | None, Query(max_length=200, description="every word must be part of the title")] = None,
    author: Annotated[str | None, Query(max_length=200, description="part of an author name (OpenAlex)")] = None,
    exclude_retracted: bool = False,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """PostgreSQL full-text search on title (weight A) + abstract (weight B), ranked by ts_rank_cd.

    Metadata filters only match papers whose metadata is known (filled by OpenAlex later).
    """
    query = select(Paper.id)
    rank = None
    if q and q.strip():
        tsquery = func.websearch_to_tsquery("english", q)
        query = query.where(Paper.search_vector.op("@@")(tsquery))
        rank = func.ts_rank_cd(Paper.search_vector, tsquery)
    if year_from is not None:
        query = query.where(Paper.year >= year_from)
    if year_to is not None:
        query = query.where(Paper.year <= year_to)
    if type:
        query = query.where(Paper.doc_type == type)
    if field is not None:
        node = db.get(TaxonomyNode, field)
        if node is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"unknown taxonomy node {field}")
        node_ids = [node.id] + list(db.scalars(select(TaxonomyNode.id).where(TaxonomyNode.parent_id == node.id)))
        query = query.where(Paper.taxonomy_topic_id.in_(node_ids))

    for name in tag or []:
        query = query.where(tagged_with(name))
    for word in keyword or []:
        phrase = Paper.search_vector.op("@@")(func.phraseto_tsquery("english", word))
        query = query.where(or_(tagged_with(word), phrase))
    for word in (title or "").split():
        query = query.where(Paper.title.icontains(word, autoescape=True))
    if author and author.strip():
        written_by = select(PaperAuthor.paper_id).join(Author, Author.id == PaperAuthor.author_id)
        query = query.where(Paper.id.in_(written_by.where(Author.name.icontains(author.strip(), autoescape=True))))
    if exclude_retracted:
        query = query.where(Paper.is_retracted.is_not(True))      # unknown is kept

    total = db.scalar(select(func.count()).select_from(query.subquery()))
    ordered = query.order_by(rank.desc(), Paper.id) if rank is not None else query.order_by(Paper.id)
    ids = list(db.scalars(ordered.limit(limit).offset(offset)))
    briefs = paper_briefs(db, engine, ids)
    return SearchOut(query=q, total=total, results=[briefs[i] for i in ids])


@router.get("/{paper_id}", response_model=PaperDetail)
def paper_detail(paper_id: int, user: CurrentUser, db: DbSession, engine: Engine):
    paper = get_paper_or_404(db, paper_id)
    brief = paper_briefs(db, engine, [paper_id])[paper_id]
    tags = db.execute(select(UserTag.tag, func.count()).where(UserTag.paper_id == paper_id)
                      .group_by(UserTag.tag).order_by(func.count().desc())).all()
    usage = aliased(PaperTag)
    papers_per_tag = select(func.count()).where(usage.tag_id == Tag.id).correlate(Tag).scalar_subquery()
    dataset_tags = db.scalars(select(Tag.name).join(PaperTag, PaperTag.tag_id == Tag.id)
                              .where(PaperTag.paper_id == paper_id).order_by(papers_per_tag.desc(), Tag.name)).all()
    library, _ = library_ids(db, user)
    savers = int(engine.popularity[paper_id]) if paper_id < engine.n_papers else 0
    return PaperDetail(**brief.model_dump(), abstract=paper.abstract, cited_by=paper.cited_by,
                       openalex_id=paper.openalex_id, n_savers_train=savers, in_library=paper_id in library,
                       dataset_tags=list(dataset_tags),
                       tags=[TagCount(tag=tag, count=count) for tag, count in tags],
                       my_vote=latest_votes(db, user).get(paper_id))


@router.get("/{paper_id}/similar", response_model=SimilarOut)
def similar_papers(paper_id: int, user: CurrentUser, db: DbSession, engine: Engine,
                   k: Annotated[int, Query(ge=1, le=50)] = 10):
    """Nearest papers by SPECTER2 cosine (FAISS)."""
    get_paper_or_404(db, paper_id)
    if paper_id >= engine.n_papers:
        return SimilarOut(paper_id=paper_id, similar=[])
    neighbours = engine.similar(paper_id, k)
    briefs = paper_briefs(db, engine, [p for p, _ in neighbours])
    return SimilarOut(paper_id=paper_id, similar=[SimilarPaper(paper=briefs[p], similarity=round(s, 4)) for p, s in neighbours])


@router.get("/{paper_id}/citations", response_model=CitationsOut)
def citation_links(paper_id: int, user: CurrentUser, db: DbSession, engine: Engine,
                   k: Annotated[int, Query(ge=1, le=50)] = 10):
    """Papers linked to this one by a citation in CiteULike-a, the most saved first."""
    get_paper_or_404(db, paper_id)
    linked = engine.cited_with(paper_id)
    briefs = paper_briefs(db, engine, linked[:k])
    return CitationsOut(paper_id=paper_id, total=len(linked), papers=[briefs[p] for p in linked[:k]])


@router.post("/import", status_code=status.HTTP_501_NOT_IMPLEMENTED)
def import_paper(user: CurrentUser):
    """Import a paper by DOI (Crossref / OpenAlex): a later stage."""
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, detail="paper import arrives in a later stage")
