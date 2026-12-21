"""GET/PATCH /me, GET /me/interest-profile, /profile/interests, /library: the user's own data."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert

from backend.app.api.deps import DbSession, Engine, get_paper_or_404, paper_briefs
from backend.app.api.schemas import (
    ContributionsOut, InterestOut, InterestsIn, LibraryEntry, LibraryOut, UserOut, UserPatch, WeightIn,
)
from backend.app.core.security import CurrentUser
from backend.app.db.models import ExplanationRating, Feedback, InteractionPortal, TaxonomyNode, UserInterest, UserTag
from backend.app.services.library import library_ids, user_context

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


@router.get("/me/interest-profile")
def interest_profile(user: CurrentUser, db: DbSession, engine: Engine):
    """What the system believes the user works on, and the evidence for it.

    Keywords (TF-IDF), topic distribution (current topic provider), the 1-4 interest clusters used by
    the semantic recommender with 3 representative papers each, the Bubble Meter, and the topics the
    user boosted or muted.
    """
    profile = engine.interest_profile(user_context(db, user, engine))
    shown = {p for cluster in profile["clusters"] for p in cluster["representative_paper_ids"]}
    briefs = paper_briefs(db, engine, sorted(shown))
    for cluster in profile["clusters"]:
        cluster["representative_papers"] = [{"id": p, "title": briefs[p].title}
                                            for p in cluster.pop("representative_paper_ids")]
    return {"user_id": user.id} | profile | {"interests": read_interests(user, db)}


@router.get("/me/contributions", response_model=ContributionsOut)
def read_contributions(user: CurrentUser, db: DbSession):
    """How much this user added to the living dataset (never mixed with the frozen CiteULike-a data)."""
    def distinct_papers(model, *conditions) -> int:
        return db.scalar(select(func.count(func.distinct(model.paper_id))).where(model.user_id == user.id, *conditions)) or 0

    return ContributionsOut(
        saves=distinct_papers(InteractionPortal, InteractionPortal.action == "save"),
        votes=distinct_papers(Feedback),
        tags=db.scalar(select(func.count()).select_from(UserTag).where(UserTag.user_id == user.id)) or 0,
        ratings=distinct_papers(ExplanationRating),
    )


@router.get("/profile/interests", response_model=list[InterestOut])
def read_interests(user: CurrentUser, db: DbSession):
    rows = db.execute(
        select(UserInterest.taxonomy_node_id, TaxonomyNode.name, TaxonomyNode.level, UserInterest.weight)
        .join(TaxonomyNode, TaxonomyNode.id == UserInterest.taxonomy_node_id)
        .where(UserInterest.user_id == user.id).order_by(UserInterest.weight.desc())
    ).all()
    return [InterestOut(node_id=r[0], name=r[1], level=r[2], weight=r[3],
                        status="boosted" if r[3] > 0 else "muted") for r in rows]


@router.put("/profile/interests", response_model=list[InterestOut])
def replace_interests(body: InterestsIn, user: CurrentUser, db: DbSession):
    """Replace all the user's interests: weight > 0 adds or boosts a topic, weight < 0 mutes it."""
    node_ids = {interest.node_id for interest in body.interests}
    known = set(db.scalars(select(TaxonomyNode.id).where(TaxonomyNode.id.in_(node_ids))))
    if node_ids - known:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"unknown taxonomy nodes {sorted(node_ids - known)}")
    db.execute(delete(UserInterest).where(UserInterest.user_id == user.id))
    for node_id, weight in {i.node_id: i.weight for i in body.interests}.items():   # last one wins
        db.add(UserInterest(user_id=user.id, taxonomy_node_id=node_id, weight=weight))
    db.commit()
    return read_interests(user, db)


@router.put("/profile/interests/{node_id}", response_model=list[InterestOut])
def set_interest(node_id: int, body: WeightIn, user: CurrentUser, db: DbSession):
    """Add, boost (weight > 0) or mute (weight < 0) one topic, leaving the others as they are."""
    if db.get(TaxonomyNode, node_id) is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"unknown taxonomy node {node_id}")
    statement = insert(UserInterest).values(user_id=user.id, taxonomy_node_id=node_id, weight=body.weight)
    db.execute(statement.on_conflict_do_update(index_elements=["user_id", "taxonomy_node_id"],
                                               set_={"weight": body.weight}))
    db.commit()
    return read_interests(user, db)


@router.delete("/profile/interests/{node_id}", response_model=list[InterestOut])
def forget_interest(node_id: int, user: CurrentUser, db: DbSession):
    """Forget a boost or a mute: the topic is ranked normally again."""
    db.execute(delete(UserInterest).where(UserInterest.user_id == user.id, UserInterest.taxonomy_node_id == node_id))
    db.commit()
    return read_interests(user, db)


@router.get("/library", response_model=LibraryOut)
def read_library(user: CurrentUser, db: DbSession, engine: Engine):
    """Train papers (dataset users) + portal saves - portal removals."""
    library, train = library_ids(db, user)
    briefs = paper_briefs(db, engine, library)
    saved_at = dict(db.execute(
        select(InteractionPortal.paper_id, func.max(InteractionPortal.created_at))
        .where(InteractionPortal.user_id == user.id, InteractionPortal.action == "save")
        .group_by(InteractionPortal.paper_id)).all())
    entries = [LibraryEntry(paper=briefs[p], source="dataset" if p in train else "portal", saved_at=saved_at.get(p))
               for p in library]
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
