"""The living dataset: POST/DELETE /feedback, POST /explanations/{paper_id}/rating, POST/GET /tags.

Every row is timestamped and kept apart from the frozen CiteULike-a data. A thumbs down
removes the paper from the user's next recommendations at once (services/library.py).
"""

from __future__ import annotations

from fastapi import APIRouter, status
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert

from backend.app.api.deps import DbSession, get_paper_or_404
from backend.app.api.schemas import CreatedOut, FeedbackIn, RatingIn, TagIn
from backend.app.core.security import CurrentUser
from backend.app.db.models import ExplanationRating, Feedback, UserTag

router = APIRouter(tags=["living dataset"])


@router.post("/feedback", response_model=CreatedOut, status_code=status.HTTP_201_CREATED)
def give_feedback(body: FeedbackIn, user: CurrentUser, db: DbSession):
    """Thumbs up (+1) or down (-1), with an optional 'not interested because' reason."""
    get_paper_or_404(db, body.paper_id)
    row = Feedback(user_id=user.id, **body.model_dump())
    db.add(row)
    db.commit()
    return CreatedOut(id=row.id, created_at=row.created_at)


@router.delete("/feedback/{paper_id}")
def withdraw_feedback(paper_id: int, user: CurrentUser, db: DbSession):
    """Undo: forget the caller's own votes on this paper, as if they had never voted."""
    deleted = db.execute(delete(Feedback).where(Feedback.user_id == user.id, Feedback.paper_id == paper_id)).rowcount
    db.commit()
    return {"paper_id": paper_id, "withdrawn": deleted}


@router.post("/explanations/{paper_id}/rating", response_model=CreatedOut, status_code=status.HTTP_201_CREATED)
def rate_explanation(paper_id: int, body: RatingIn, user: CurrentUser, db: DbSession):
    """Was this explanation helpful? (data to measure XAI quality)."""
    get_paper_or_404(db, paper_id)
    row = ExplanationRating(user_id=user.id, paper_id=paper_id, helpful=body.helpful)
    db.add(row)
    db.commit()
    return CreatedOut(id=row.id, created_at=row.created_at)


@router.post("/tags", status_code=status.HTTP_201_CREATED)
def add_tag(body: TagIn, user: CurrentUser, db: DbSession):
    """A crowdsourced tag (lower-cased); adding the same tag twice is a no-op."""
    get_paper_or_404(db, body.paper_id)
    statement = insert(UserTag).values(user_id=user.id, paper_id=body.paper_id, tag=body.tag)
    db.execute(statement.on_conflict_do_nothing(index_elements=["user_id", "paper_id", "tag"]))
    db.commit()
    return {"paper_id": body.paper_id, "tag": body.tag}


@router.get("/tags")
def list_tags(paper_id: int, user: CurrentUser, db: DbSession):
    """All portal tags of a paper with how many users added each, plus the caller's own."""
    rows = db.execute(select(UserTag.tag, func.count()).where(UserTag.paper_id == paper_id)
                      .group_by(UserTag.tag).order_by(func.count().desc(), UserTag.tag)).all()
    mine = set(db.scalars(select(UserTag.tag).where(UserTag.paper_id == paper_id, UserTag.user_id == user.id)))
    return {"paper_id": paper_id, "tags": [{"tag": t, "count": c, "mine": t in mine} for t, c in rows]}
