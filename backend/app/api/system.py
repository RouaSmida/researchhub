"""GET /health (public) and POST /chat (501 until the assistant stage)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import text

from backend.app.api.deps import DbSession
from backend.app.core.limiter import SENSITIVE_LIMIT, limiter
from backend.app.core.security import CurrentUser

router = APIRouter(tags=["system"])


@router.get("/health")
@limiter.exempt
def health(request: Request, db: DbSession):
    """Liveness: the API answers, the database answers, the engine is in memory."""
    db.execute(text("SELECT 1"))
    engine = getattr(request.app.state, "engine", None)
    return {"status": "ok", "database": "ok",
            "engine": {"loaded": engine is not None,
                       "load_seconds": round(engine.load_seconds, 1) if engine else None,
                       "topic_source": engine.topics.source if engine else None}}


@router.post("/chat", status_code=status.HTTP_501_NOT_IMPLEMENTED)
@limiter.limit(SENSITIVE_LIMIT)
def chat(request: Request, user: CurrentUser):
    """The research assistant (agent + RAG) arrives in a later stage. Limited to 10/minute."""
    raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, detail="the assistant arrives in a later stage")
