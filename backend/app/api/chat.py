"""POST /chat, GET /chat/history, DELETE /chat/history, GET /chat/status: the ResearchHub Assistant.

POST /chat runs one agent turn (engine/agent.py) for the signed-in user and stores both messages
in chat_messages (living dataset). It is limited to 10 requests/minute per user, like /auth/login,
because each turn can call the LLM up to 5 times. Answers come only from ResearchHub papers; every
citation is checked against the papers the tools returned in that turn.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from backend.app.api.deps import DbSession, Engine, authors_of
from backend.app.core.limiter import SENSITIVE_LIMIT, limiter
from backend.app.core.security import CurrentUser
from backend.app.db.models import ChatMessage, Paper
from backend.app.services.chat import get_chat_service
from backend.app.services.library import user_context

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["assistant"])
HISTORY_FOR_CONTEXT = 6


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    paper_id: int | None = Field(default=None, description="set by 'Ask about this paper'")


class CitedPaper(BaseModel):
    paper_id: int
    title: str
    year: int | None = None
    authors: list[str] = []
    subfield: str | None = None


class ToolStepOut(BaseModel):
    name: str
    args: dict
    summary: str
    milliseconds: float
    error: str | None = None


class ChatOut(BaseModel):
    message_id: int
    answer: str
    cited: list[CitedPaper]
    steps: list[ToolStepOut]
    mode: str
    refused: bool
    uncited: bool
    removed_ids: list[int]
    fallback_reason: str | None
    seconds: float
    created_at: datetime


class HistoryMessage(BaseModel):
    id: int
    role: str
    content: str
    cited: list[CitedPaper]
    steps: list[ToolStepOut]
    mode: str | None
    created_at: datetime


@router.post("", response_model=ChatOut)
@limiter.limit(SENSITIVE_LIMIT)
def chat(request: Request, body: ChatIn, user: CurrentUser, db: DbSession, engine: Engine):
    """One Assistant turn: tools (max 4 calls) + grounded answer with checked [P<id>] citations."""
    service = get_chat_service(request.app)
    context = user_context(db, user, engine)
    recent = db.scalars(select(ChatMessage).where(ChatMessage.user_id == user.id)
                        .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc()).limit(HISTORY_FOR_CONTEXT)).all()
    history = [{"role": m.role, "text": m.content} for m in reversed(recent)]
    note, title, chunk = "", None, None
    if body.paper_id is not None and 0 <= body.paper_id < len(service.chunks):
        chunk = service.chunks[body.paper_id]
        title = chunk.title
        note = f"(The user is looking at paper P{chunk.paper_id}: \u201c{title}\u201d. \"This paper\" means P{chunk.paper_id}.)"
    answer = service.agent(context).run(body.message, history, context_paper_id=body.paper_id, context_note=note,
                                        context_title=title, context_chunk=chunk)

    steps = [step.__dict__ for step in answer.steps]
    db.add(ChatMessage(user_id=user.id, role="user", content=body.message))
    reply = ChatMessage(user_id=user.id, role="assistant", content=answer.text,
                        cited_ids=[c["paper_id"] for c in answer.cited], tools_used=steps, mode=answer.mode)
    db.add(reply)
    db.commit()
    db.refresh(reply)
    logger.info("assistant turn user=%s mode=%s tools=%s cited=%s %.2fs", user.id, answer.mode,
                [s["name"] for s in steps], reply.cited_ids, answer.seconds)
    return ChatOut(message_id=reply.id, answer=answer.text, cited=[CitedPaper(**c) for c in answer.cited],
                   steps=[ToolStepOut(**s) for s in steps], mode=answer.mode, refused=answer.refused,
                   uncited=answer.uncited, removed_ids=answer.removed_ids, fallback_reason=answer.fallback_reason,
                   seconds=answer.seconds, created_at=reply.created_at)


@router.get("/history", response_model=list[HistoryMessage])
def history(user: CurrentUser, db: DbSession, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    """The user's last `limit` messages, oldest first, with the cited papers' title, year and authors."""
    rows = list(reversed(db.scalars(select(ChatMessage).where(ChatMessage.user_id == user.id)
                                    .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
                                    .limit(limit)).all()))
    wanted = sorted({paper_id for row in rows for paper_id in row.cited_ids})
    papers = {pid: (title, year) for pid, title, year in
              db.execute(select(Paper.id, Paper.title, Paper.year).where(Paper.id.in_(wanted))).all()} if wanted else {}
    authors = authors_of(db, wanted) if wanted else {}
    messages = []
    for row in rows:
        cited = [CitedPaper(paper_id=pid, title=papers[pid][0], year=papers[pid][1], authors=authors.get(pid, []))
                 for pid in row.cited_ids if pid in papers]
        messages.append(HistoryMessage(id=row.id, role=row.role, content=row.content, cited=cited,
                                       steps=[ToolStepOut(**s) for s in row.tools_used], mode=row.mode,
                                       created_at=row.created_at))
    return messages


@router.delete("/history")
def delete_history(user: CurrentUser, db: DbSession) -> dict:
    """Delete all of the user's Assistant messages."""
    result = db.execute(delete(ChatMessage).where(ChatMessage.user_id == user.id))
    db.commit()
    return {"deleted": result.rowcount}


@router.get("/status")
def status(request: Request, user: CurrentUser) -> dict:
    """Provider, model and mode (never the key), and the encoder's load cost once it is loaded.

    Each API worker process has its own Assistant, so this describes the worker that answers."""
    service = getattr(request.app.state, "chat_service", None)
    if service is None:
        return {"ready": False, "note": "this API worker loads the Assistant on its first question"}
    return {"ready": True, **service.status()}
