"""GET /health (public). The Assistant (POST /chat) lives in api/chat.py."""

from __future__ import annotations

from fastapi import APIRouter, Request
from sqlalchemy import text

from backend.app.api.deps import DbSession
from backend.app.core.limiter import limiter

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
