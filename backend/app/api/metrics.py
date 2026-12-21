"""GET /metrics/offline (reports/metrics_val.json) and GET /metrics/live (portal counters). Admin only."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter
from sqlalchemy import func, select

from backend.app.api.deps import DbSession, Engine
from backend.app.core.middleware import recent_latencies
from backend.app.core.security import AdminUser
from backend.app.db.models import (
    ExplanationRating, Feedback, InteractionPortal, Paper, User, UserInterest, UserTag,
)
from engine.data import N_PAPERS

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get("/offline")
def offline_metrics(admin: AdminUser, engine: Engine):
    """The offline evaluation report (VAL split), as written by pipeline/evaluate.py."""
    return engine.offline_metrics()


@router.get("/live")
def live_metrics(admin: AdminUser, db: DbSession):
    """How much the living dataset has grown, and recent API latency per endpoint."""
    def count(statement) -> int:
        return int(db.scalar(statement) or 0)

    actions = dict(db.execute(select(InteractionPortal.action, func.count()).group_by(InteractionPortal.action)).all())
    votes = dict(db.execute(select(Feedback.vote, func.count()).group_by(Feedback.vote)).all())
    latency = {endpoint: {"n": len(values), "p50_ms": round(float(np.percentile(values, 50)), 1),
                          "p95_ms": round(float(np.percentile(values, 95)), 1)}
               for endpoint, values in recent_latencies.items() if values}
    return {
        "portal_users": count(select(func.count()).select_from(User).where(User.dataset_user_id.is_(None))),
        "portal_saves": int(actions.get("save", 0)),
        "portal_removes": int(actions.get("remove", 0)),
        "portal_clicks": int(actions.get("click", 0)),
        "feedback_up": int(votes.get(1, 0)),
        "feedback_down": int(votes.get(-1, 0)),
        "tags": count(select(func.count()).select_from(UserTag)),
        "explanation_ratings": count(select(func.count()).select_from(ExplanationRating)),
        "explanation_helpful": count(select(func.count()).select_from(ExplanationRating).where(ExplanationRating.helpful)),
        "users_with_interests": count(select(func.count(func.distinct(UserInterest.user_id)))),
        "imported_papers": count(select(func.count()).select_from(Paper).where(Paper.id >= N_PAPERS)),
        "latency_by_endpoint": latency,
    }
