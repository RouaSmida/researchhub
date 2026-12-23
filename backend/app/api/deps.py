"""Shared route dependencies: the engine singleton, the user's context, paper serialisation."""

from __future__ import annotations

from collections import defaultdict
from typing import Annotated

from fastapi import Depends, HTTPException, Query, Request, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.api.schemas import PaperBrief
from backend.app.core.security import CurrentUser
from backend.app.db.models import Author, Paper, PaperAuthor, PaperTag, Tag, User, UserTag
from backend.app.db.session import get_db
from backend.app.services.engine import EngineService

DbSession = Annotated[Session, Depends(get_db)]


def get_engine(request: Request) -> EngineService:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="recommendation engine not loaded")
    return engine


Engine = Annotated[EngineService, Depends(get_engine)]


def get_target_user(
    user: CurrentUser,
    db: DbSession,
    user_id: Annotated[int | None, Query(description="defaults to yourself; others need admin")] = None,
) -> User:
    """Whose recommendations to compute: the signed-in user, or (admin only) any other user. Read-only routes."""
    if user_id is None or user_id == user.id:
        return user
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="only admins can look at other users")
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"user {user_id} not found")
    return target


TargetUser = Annotated[User, Depends(get_target_user)]


N_TOP_TAGS = 3
_dataset_tag_usage: dict[int, int] = {}   # {tag_id: number of papers}; the CiteULike-a tags are frozen


def dataset_tag_usage(db: Session) -> dict[int, int]:
    """How many papers carry each CiteULike-a tag, counted once per process."""
    if not _dataset_tag_usage:
        rows = db.execute(select(PaperTag.tag_id, func.count()).group_by(PaperTag.tag_id)).all()
        _dataset_tag_usage.update({tag_id: count for tag_id, count in rows})
    return _dataset_tag_usage


def authors_of(db: Session, paper_ids: list[int]) -> dict[int, list[str]]:
    """{paper_id: author names in author order}; empty until OpenAlex fills paper_authors."""
    authors: dict[int, list[str]] = defaultdict(list)
    rows = db.execute(select(PaperAuthor.paper_id, Author.name).join(Author, Author.id == PaperAuthor.author_id)
                      .where(PaperAuthor.paper_id.in_(paper_ids))
                      .order_by(PaperAuthor.paper_id, PaperAuthor.position, Author.id))
    for paper_id, name in rows:
        authors[paper_id].append(name)
    return authors


def top_tags_of(db: Session, paper_ids: list[int]) -> dict[int, list[str]]:
    """{paper_id: up to 3 tags}: tags added in the portal first, then the most used dataset tags."""
    tags: dict[int, list[str]] = defaultdict(list)
    portal = db.execute(select(UserTag.paper_id, UserTag.tag).where(UserTag.paper_id.in_(paper_ids))
                        .group_by(UserTag.paper_id, UserTag.tag).order_by(func.count().desc(), UserTag.tag))
    for paper_id, name in portal:
        tags[paper_id].append(name)
    usage = dataset_tag_usage(db)
    dataset = db.execute(select(PaperTag.paper_id, PaperTag.tag_id, Tag.name).join(Tag, Tag.id == PaperTag.tag_id)
                         .where(PaperTag.paper_id.in_(paper_ids))).all()
    for paper_id, _, name in sorted(dataset, key=lambda row: (-usage.get(row.tag_id, 0), row.name)):
        if name not in tags[paper_id]:
            tags[paper_id].append(name)
    return {paper_id: names[:N_TOP_TAGS] for paper_id, names in tags.items()}


def paper_briefs(db: Session, engine: EngineService | None, paper_ids: list[int]) -> dict[int, PaperBrief]:
    """{paper_id: PaperBrief} for many papers in a fixed number of queries (topic from the engine)."""
    if not paper_ids:
        return {}
    rows = db.execute(select(Paper.id, Paper.title, Paper.year, Paper.venue, Paper.doc_type, Paper.is_retracted,
                             Paper.venue_rank, Paper.venue_rank_source)
                      .where(Paper.id.in_(paper_ids))).all()
    authors = authors_of(db, paper_ids)
    tags = top_tags_of(db, paper_ids)
    briefs = {}
    for row in rows:
        topic, inferred = None, False
        if engine is not None and row.id < engine.n_papers:
            topic = engine.topic_info(int(engine.topics.paper_topic[row.id]))
            inferred = engine.topics.inferred is not None and bool(engine.topics.inferred[row.id])
        briefs[row.id] = PaperBrief(id=row.id, title=row.title, year=row.year, venue=row.venue,
                                    doc_type=row.doc_type, is_retracted=row.is_retracted,
                                    venue_rank=row.venue_rank, venue_rank_source=row.venue_rank_source, topic=topic,
                                    topic_inferred=inferred, authors=authors.get(row.id, []),
                                    top_tags=tags.get(row.id, []))
    return briefs


def get_paper_or_404(db: Session, paper_id: int) -> Paper:
    paper = db.get(Paper, paper_id)
    if paper is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"paper {paper_id} not found")
    return paper
