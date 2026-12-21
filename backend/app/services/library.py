"""Build a user's library and preferences from the database (one UserContext per request).

library  = the user's TRAIN interactions (dataset users only)
           + papers saved in the portal - papers removed in the portal (latest action wins)
excluded = papers whose latest vote from this user is a thumbs down: they disappear from the
           user's next recommendations immediately (no retraining needed).
Interests are taxonomy nodes; a field-level choice expands to all its subfields (engine topics).
"""

from __future__ import annotations

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.app.db.models import InteractionOriginal, TaxonomyNode, User, UserInterest
from backend.app.services.engine import EngineService, UserContext

LATEST_PORTAL_ACTIONS = text("""
    SELECT DISTINCT ON (paper_id) paper_id, action
    FROM interactions_portal
    WHERE user_id = :user_id AND action IN ('save', 'remove')
    ORDER BY paper_id, created_at DESC, id DESC
""")

DOWNVOTED = text("""
    SELECT paper_id FROM (
        SELECT DISTINCT ON (paper_id) paper_id, vote
        FROM feedback WHERE user_id = :user_id
        ORDER BY paper_id, created_at DESC, id DESC
    ) latest WHERE vote = -1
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


def library_ids(db: Session, user: User) -> tuple[list[int], set[int]]:
    """(sorted library paper_ids, the train part) for this user."""
    train = train_papers(db, user)
    library = set(train)
    for paper_id, action in portal_actions(db, user).items():
        if action == "save":
            library.add(paper_id)
        else:
            library.discard(paper_id)
    return sorted(library), train


def interest_topic_ids(db: Session, user: User, engine: EngineService) -> list[int]:
    """Engine topic ids chosen by the user, for the current topic source; fields expand to subfields."""
    rows = db.execute(
        select(TaxonomyNode.level, TaxonomyNode.external_id)
        .join(UserInterest, UserInterest.taxonomy_node_id == TaxonomyNode.id)
        .where(UserInterest.user_id == user.id, TaxonomyNode.source == engine.topics.source)
    ).all()
    topics: set[int] = set()
    for level, external_id in rows:
        if level == "subfield":
            topics.add(external_id)
        elif level == "field":
            topics.update(t for t, parent in engine.topics.topic_parent.items() if parent == external_id)
    return sorted(topics)


def user_context(db: Session, user: User, engine: EngineService) -> UserContext:
    library, train = library_ids(db, user)
    excluded = [row.paper_id for row in db.execute(DOWNVOTED, {"user_id": user.id})]
    return UserContext(
        dataset_user_id=user.dataset_user_id,
        library=np.array(library, dtype=np.int64),
        library_is_train=user.dataset_user_id is not None and set(library) == train,
        excluded=np.array(excluded, dtype=np.int64),
        interest_topic_ids=interest_topic_ids(db, user, engine),
    )
