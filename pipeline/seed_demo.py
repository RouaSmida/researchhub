"""Create (or reset) the three demo personas used in the functional demonstration (Deliverable 3).

    python pipeline/seed_demo.py                      # DATABASE_URL from .env
    python pipeline/seed_demo.py --database-url ...   # another database
    make demo-reset                                   # the same, from the repository root

Personas (password = DEMO_PASSWORD from .env, the same as the 5,551 dataset demo accounts):
    amira.demo@researchhub.local    Amira, established researcher: a copy of dataset user 503's train library
                                    (22 papers), with one boosted topic (Human-Computer Interaction) and one
                                    muted topic (Education) already set.
    youssef.demo@researchhub.local  Youssef, new researcher who saved 3 recommender-systems papers.
    salma.demo@researchhub.local    Salma, cold start: picked 3 topics at onboarding, no saves.

Idempotent: every run puts the three accounts back in exactly this state. It deletes their saves,
removals, votes, tags, explanation ratings, interests and Assistant conversations, then writes the persona state again. The
account ids stay the same, and no other account is touched.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import create_engine, delete, select, text
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.core.security import hash_password  # noqa: E402
from backend.app.db.models import (  # noqa: E402
    ChatMessage, ExplanationRating, Feedback, InteractionOriginal, InteractionPortal, TaxonomyNode, User, UserInterest,
    UserTag,
)

SOURCE_USER = 503  # the dataset researcher whose train library Amira copies


@dataclass
class Persona:
    email: str
    name: str
    institution: str
    statement: str | None = None
    saved_papers: list[int] = field(default_factory=list)       # explicit paper ids; Amira's come from user 503
    copy_train_of: int | None = None
    interests: dict[str, float] = field(default_factory=dict)   # OpenAlex subfield name -> weight (> 0 boost, < 0 mute)


PERSONAS = [
    Persona(email="amira.demo@researchhub.local", name="Amira — established researcher",
            institution="Tunis Business School", copy_train_of=SOURCE_USER,
            interests={"Human-Computer Interaction": 2.0, "Education": -1.0}),
    Persona(email="youssef.demo@researchhub.local", name="Youssef — new researcher with 3 saves",
            institution="Tunis Business School",
            # Evaluating collaborative filtering recommender systems; Toward the Next Generation of Recommender
            # Systems (survey); Amazon.com Recommendations: Item-to-Item Collaborative Filtering.
            saved_papers=[2489, 2462, 2794]),
    Persona(email="salma.demo@researchhub.local", name="Salma — cold start",
            institution="Tunis Business School",
            interests={"Cognitive Neuroscience": 1.0, "Experimental and Cognitive Psychology": 1.0,
                       "Artificial Intelligence": 1.0}),
]


def read_env(name: str) -> str:
    """A value from the environment, else from the repository's .env (never printed)."""
    if os.environ.get(name):
        return os.environ[name]
    env_file = ROOT / ".env"
    for line in env_file.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == name:
            return value.strip()
    raise SystemExit(f"{name} is not set (environment or .env)")


def subfield_node(db: Session, name: str) -> int:
    node_id = db.scalar(select(TaxonomyNode.id).where(
        TaxonomyNode.source == "openalex", TaxonomyNode.level == "subfield", TaxonomyNode.name == name))
    if node_id is None:
        raise SystemExit(f"OpenAlex subfield {name!r} not found: run pipeline/seed_db.py first")
    return node_id


def library_of(db: Session, persona: Persona) -> list[int]:
    if persona.copy_train_of is None:
        return persona.saved_papers
    return sorted(db.scalars(select(InteractionOriginal.paper_id).where(
        InteractionOriginal.user_id == persona.copy_train_of, InteractionOriginal.split == "train")))


def reset_persona(db: Session, persona: Persona, password_hash: str) -> tuple[User, int, int]:
    """Create the account if needed, wipe everything it did, and write the persona state."""
    user = db.scalar(select(User).where(User.email == persona.email))
    if user is None:
        user = User(email=persona.email, password_hash=password_hash)
        db.add(user)
        db.flush()
    user.password_hash = password_hash
    user.role = "researcher"
    user.name = persona.name
    user.institution = persona.institution
    user.research_statement = persona.statement
    for table in (InteractionPortal, Feedback, ExplanationRating, UserTag, UserInterest, ChatMessage):
        db.execute(delete(table).where(table.user_id == user.id))

    papers = library_of(db, persona)
    for paper_id in papers:
        db.add(InteractionPortal(user_id=user.id, paper_id=paper_id, action="save"))
    for name, weight in persona.interests.items():
        db.add(UserInterest(user_id=user.id, taxonomy_node_id=subfield_node(db, name), weight=weight))
    return user, len(papers), len(persona.interests)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--database-url", help="defaults to DATABASE_URL (environment or .env)")
    args = parser.parse_args()
    engine = create_engine(args.database_url or read_env("DATABASE_URL"))
    password_hash = hash_password(read_env("DEMO_PASSWORD"))
    with Session(engine) as db:
        if db.scalar(select(User.id).where(User.id == SOURCE_USER)) is None:
            raise SystemExit(f"dataset user {SOURCE_USER} not found: run pipeline/seed_db.py first")
        for persona in PERSONAS:
            user, n_saves, n_interests = reset_persona(db, persona, password_hash)
            print(f"{persona.email:34s} id {user.id:>6}  saves {n_saves:>2}  interests {n_interests}")
        db.commit()
        total = db.execute(text("SELECT count(*) FROM interactions_portal")).scalar()
    print(f"done; the portal now holds {total:,} save/remove actions in all")


if __name__ == "__main__":
    main()
