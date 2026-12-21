"""Shared route dependencies: the engine singleton, the user's context, paper serialisation."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.schemas import PaperBrief
from backend.app.db.models import Paper
from backend.app.db.session import get_db
from backend.app.services.engine import EngineService

DbSession = Annotated[Session, Depends(get_db)]


def get_engine(request: Request) -> EngineService:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="recommendation engine not loaded")
    return engine


Engine = Annotated[EngineService, Depends(get_engine)]


def paper_briefs(db: Session, engine: EngineService | None, paper_ids: list[int]) -> dict[int, PaperBrief]:
    """{paper_id: PaperBrief} for many papers in one query (metadata from the DB, topic from the engine)."""
    if not paper_ids:
        return {}
    rows = db.execute(select(Paper.id, Paper.title, Paper.year, Paper.venue, Paper.doc_type, Paper.is_retracted)
                      .where(Paper.id.in_(paper_ids))).all()
    briefs = {}
    for row in rows:
        topic = None
        if engine is not None and row.id < engine.n_papers:
            topic = engine.topic_info(int(engine.topics.paper_topic[row.id]))
        briefs[row.id] = PaperBrief(id=row.id, title=row.title, year=row.year, venue=row.venue,
                                    doc_type=row.doc_type, is_retracted=row.is_retracted, topic=topic)
    return briefs


def get_paper_or_404(db: Session, paper_id: int) -> Paper:
    paper = db.get(Paper, paper_id)
    if paper is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"paper {paper_id} not found")
    return paper
