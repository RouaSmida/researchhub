"""GET/PATCH /me, GET/PUT /profile/interests, GET/POST/DELETE /library: the user's own data."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import delete, select

from backend.app.api.deps import DbSession, Engine, get_paper_or_404, paper_briefs
from backend.app.api.schemas import InterestOut, InterestsIn, LibraryEntry, LibraryOut, UserOut, UserPatch
from backend.app.core.security import CurrentUser
from backend.app.db.models import InteractionPortal, TaxonomyNode, UserInterest
from backend.app.services.library import library_ids

router = APIRouter(tags=["profile"])


@router.get("/me", response_model=UserOut)
def read_me(user: CurrentUser):
    return user


@router.patch("/me", response_model=UserOut)
def update_me(body: UserPatch, user: CurrentUser, db: DbSession):
    for key, value in body.model_dump(exclude_unset=True).items():
        setattr(user, key, value)
    db.add(user)
    db.commit()
    return user


@router.get("/profile/interests", response_model=list[InterestOut])
def read_interests(user: CurrentUser, db: DbSession):
    rows = db.execute(
        select(UserInterest.taxonomy_node_id, TaxonomyNode.name, TaxonomyNode.level, UserInterest.weight)
        .join(TaxonomyNode, TaxonomyNode.id == UserInterest.taxonomy_node_id)
        .where(UserInterest.user_id == user.id).order_by(UserInterest.weight.desc())
    ).all()
    return [InterestOut(node_id=r[0], name=r[1], level=r[2], weight=r[3]) for r in rows]


@router.put("/profile/interests", response_model=list[InterestOut])
def replace_interests(body: InterestsIn, user: CurrentUser, db: DbSession):
    """Replace the user's interests (taxonomy nodes); used for onboarding and cold start."""
    node_ids = {interest.node_id for interest in body.interests}
    known = set(db.scalars(select(TaxonomyNode.id).where(TaxonomyNode.id.in_(node_ids))))
    if node_ids - known:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"unknown taxonomy nodes {sorted(node_ids - known)}")
    db.execute(delete(UserInterest).where(UserInterest.user_id == user.id))
    for interest in body.interests:
        db.add(UserInterest(user_id=user.id, taxonomy_node_id=interest.node_id, weight=interest.weight))
    db.commit()
    return read_interests(user, db)


@router.get("/library", response_model=LibraryOut)
def read_library(user: CurrentUser, db: DbSession, engine: Engine):
    """Train papers (dataset users) + portal saves - portal removals."""
    library, train = library_ids(db, user)
    briefs = paper_briefs(db, engine, library)
    entries = [LibraryEntry(paper=briefs[p], source="dataset" if p in train else "portal") for p in library]
    return LibraryOut(size=len(entries), papers=entries)


@router.post("/library/{paper_id}", status_code=status.HTTP_201_CREATED)
def save_paper(paper_id: int, user: CurrentUser, db: DbSession):
    """Save a paper: a timestamped 'save' row in interactions_portal (the living dataset)."""
    get_paper_or_404(db, paper_id)
    library, _ = library_ids(db, user)
    if paper_id in library:
        return {"paper_id": paper_id, "saved": True, "already_in_library": True}
    db.add(InteractionPortal(user_id=user.id, paper_id=paper_id, action="save"))
    db.commit()
    return {"paper_id": paper_id, "saved": True, "already_in_library": False}


@router.delete("/library/{paper_id}")
def remove_paper(paper_id: int, user: CurrentUser, db: DbSession):
    """Remove a paper: a 'remove' row (history is kept; the frozen dataset is never modified)."""
    library, _ = library_ids(db, user)
    if paper_id not in library:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"paper {paper_id} is not in your library")
    db.add(InteractionPortal(user_id=user.id, paper_id=paper_id, action="remove"))
    db.commit()
    return {"paper_id": paper_id, "saved": False}
