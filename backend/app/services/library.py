"""Build a user's library and preferences from the database (one UserContext per request).

library  = the user's TRAIN interactions (dataset users only)
           + papers saved in the portal - papers removed in the portal (latest action wins)
excluded = papers whose latest vote from this user is a thumbs down: they disappear from the
           user's next recommendations immediately (no retraining needed).
removed  = papers whose latest portal action is "remove": previously selected papers, so they are
           not recommended again either (saving one again puts it back in the library).
Interests are taxonomy nodes: weight > 0 adds/boosts a topic, weight < 0 mutes it. A field-level
choice applies to all its subfields (engine topics); a choice on the subfield itself wins over it.
"""

from __future__ import annotations

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.app.db.models import InteractionOriginal, TaxonomyNode, User, UserInterest
from backend.app.services.engine import EngineService, UserContext
from engine.reranker import TopicPreferences

LATEST_PORTAL_ACTIONS = text("""
    SELECT DISTINCT ON (paper_id) paper_id, action
    FROM interactions_portal
    WHERE user_id = :user_id AND action IN ('save', 'remove')
    ORDER BY paper_id, created_at DESC, id DESC
""")

LATEST_VOTES = text("""
    SELECT DISTINCT ON (paper_id) paper_id, vote
    FROM feedback WHERE user_id = :user_id
    ORDER BY paper_id, created_at DESC, id DESC
""")


def train_papers(db: Session, user: User) -> set[int]:
    if user.dataset_user_id is None:
        return set()
    rows = db.scalars(select(InteractionOriginal.paper_id).where(
        InteractionOriginal.user_id == user.id, InteractionOriginal.split == "train"))
    return set(rows)


def portal_actions(db: Session, user: User) -> dict[int, str]:
    """{paper_id: latest of 'save' / 'remove'} for this user."""
    return {row.paper_id: row.action for row in db.execute(LATEST_PORTAL_ACTIONS, {"user_id": user.id})}


def latest_votes(db: Session, user: User) -> dict[int, int]:
    """{paper_id: latest vote, +1 or -1} for this user."""
    return {row.paper_id: row.vote for row in db.execute(LATEST_VOTES, {"user_id": user.id})}


def library_ids(db: Session, user: User, actions: dict[int, str] | None = None) -> tuple[list[int], set[int]]:
    """(sorted library paper_ids, the train part) for this user."""
    train = train_papers(db, user)
    library = set(train)
    for paper_id, action in (portal_actions(db, user) if actions is None else actions).items():
        if action == "save":
            library.add(paper_id)
        else:
            library.discard(paper_id)
    return sorted(library), train


def topic_preferences(db: Session, user: User, engine: EngineService) -> TopicPreferences:
    """Boosted and muted engine topics, for the current topic source; fields expand to subfields."""
    rows = db.execute(
        select(TaxonomyNode.level, TaxonomyNode.external_id, UserInterest.weight)
        .join(UserInterest, UserInterest.taxonomy_node_id == TaxonomyNode.id)
        .where(UserInterest.user_id == user.id, TaxonomyNode.source == engine.topics.source)
    ).all()
    weights: dict[int, float] = {}
    for level, external_id, weight in rows:
        if level == "field":
            weights.update({t: weight for t, parent in engine.topics.topic_parent.items() if parent == external_id})
    weights.update({external_id: weight for level, external_id, weight in rows if level == "subfield"})
    return TopicPreferences(boosts={t: w for t, w in sorted(weights.items()) if w > 0},
                            muted={t for t, w in weights.items() if w < 0})


def user_context(db: Session, user: User, engine: EngineService) -> UserContext:
    actions = portal_actions(db, user)
    library, train = library_ids(db, user, actions)
    votes = latest_votes(db, user)
    return UserContext(
        dataset_user_id=user.dataset_user_id,
        library=np.array(library, dtype=np.int64),
        library_is_train=user.dataset_user_id is not None and set(library) == train,
        excluded=np.array(sorted(p for p, vote in votes.items() if vote == -1), dtype=np.int64),
        votes=votes,
        removed=np.array(sorted(p for p, action in actions.items() if action == "remove"), dtype=np.int64),
        preferences=topic_preferences(db, user, engine),
        research_statement=user.research_statement or "",
    )
