"""The PostgreSQL tables of PLAN.md "Data layer", as SQLAlchemy 2 typed models.

Two kinds of interaction data are kept apart on purpose:
- interactions_original: the frozen CiteULike-a data with its split label (train/val/test/cold_test).
  It is never written by the API, so offline evaluation stays reproducible and leak-free.
- interactions_portal, feedback, explanation_ratings, user_tags, user_interests, chat_messages:
  the living dataset, written by the portal with a timestamp on every row.
token_attributions is a cache (Integrated Gradients per paper pair); deleting it loses nothing.
Metadata columns (year, venue, doc_type, is_retracted, cited_by, doi, taxonomy) are nullable:
pipeline/seed_db.py fills them from the OpenAlex enrichment, and a paper OpenAlex did not match
keeps NULL ("unknown"), never a guessed value.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean, CheckConstraint, Computed, DateTime, Float, ForeignKey, Identity, Index, Integer, SmallInteger, String, Text,
    UniqueConstraint, func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

ROLES = ("researcher", "admin")
SPLITS = ("train", "val", "test", "cold_test")
PORTAL_ACTIONS = ("save", "remove", "click")
CHAT_ROLES = ("user", "assistant")
TAXONOMY_LEVELS = ("domain", "field", "subfield", "topic")


def one_of(column: str, values: tuple[str, ...]) -> CheckConstraint:
    allowed = ", ".join(f"'{value}'" for value in values)
    return CheckConstraint(f"{column} IN ({allowed})", name=f"{column}_allowed")


class Base(DeclarativeBase):
    pass


def created_at_column() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class User(Base):
    __tablename__ = "users"
    __table_args__ = (one_of("role", ROLES),)

    # Demo accounts use id = CiteULike-a user index (0-5,550); portal sign-ups start at 10,000.
    id: Mapped[int] = mapped_column(Integer, Identity(start=10_000), primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(100), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, server_default="researcher")
    name: Mapped[str | None] = mapped_column(String(200))
    institution: Mapped[str | None] = mapped_column(String(200))
    # One sentence about the user's research (onboarding): the text part of the cold-start profile.
    research_statement: Mapped[str | None] = mapped_column(String(500))
    # The CiteULike-a user index for the 5,551 demo accounts (NULL for portal sign-ups).
    dataset_user_id: Mapped[int | None] = mapped_column(Integer, unique=True)
    created_at: Mapped[datetime] = created_at_column()


class TaxonomyNode(Base):
    __tablename__ = "taxonomy_nodes"
    __table_args__ = (one_of("level", TAXONOMY_LEVELS), UniqueConstraint("source", "level", "external_id"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    level: Mapped[str] = mapped_column(String(20), nullable=False)
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("taxonomy_nodes.id", ondelete="CASCADE"))
    source: Mapped[str] = mapped_column(String(20), nullable=False)    # "openalex" (default) or "kmeans"
    external_id: Mapped[int] = mapped_column(Integer, nullable=False)  # id in that source (OpenAlex T123 -> 123)


class Paper(Base):
    __tablename__ = "papers"
    __table_args__ = (Index("ix_papers_search_vector", "search_vector", postgresql_using="gin"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)   # = engine paper_id (row of every artifact)
    citeulike_id: Mapped[int | None] = mapped_column(Integer, unique=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str | None] = mapped_column(Text)
    year: Mapped[int | None] = mapped_column(SmallInteger)
    venue: Mapped[str | None] = mapped_column(Text)
    doc_type: Mapped[str | None] = mapped_column(String(50))
    cited_by: Mapped[int | None] = mapped_column(Integer)
    is_retracted: Mapped[bool | None] = mapped_column(Boolean)
    openalex_id: Mapped[str | None] = mapped_column(String(40))
    doi: Mapped[str | None] = mapped_column(String(200))
    venue_type: Mapped[str | None] = mapped_column(String(50))
    # External venue quality (pipeline/build_venue_ranks.py): CORE A*/A/B/C or SJR Q1-Q4, and which edition.
    # A signal about the venue, not the paper; NULL = no rank found (shown as nothing).
    venue_rank: Mapped[str | None] = mapped_column(String(4))
    venue_rank_source: Mapped[str | None] = mapped_column(String(40))
    # The engine topic (a subfield node of the current source) and where it comes from:
    # "openalex" (given by OpenAlex), "inferred" (SPECTER2 neighbours) or "kmeans".
    taxonomy_topic_id: Mapped[int | None] = mapped_column(ForeignKey("taxonomy_nodes.id", ondelete="SET NULL"))
    topic_source: Mapped[str | None] = mapped_column(String(20))
    openalex_topic_node_id: Mapped[int | None] = mapped_column(ForeignKey("taxonomy_nodes.id", ondelete="SET NULL"))
    # Full-text search: title weighted above abstract, maintained by PostgreSQL itself.
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("setweight(to_tsvector('english', coalesce(title, '')), 'A') || "
                 "setweight(to_tsvector('english', coalesce(abstract, '')), 'B')", persisted=True),
    )


class Author(Base):
    __tablename__ = "authors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    openalex_id: Mapped[str | None] = mapped_column(String(40), unique=True)


class PaperAuthor(Base):
    __tablename__ = "paper_authors"

    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    author_id: Mapped[int] = mapped_column(ForeignKey("authors.id", ondelete="CASCADE"), primary_key=True)
    position: Mapped[int | None] = mapped_column(SmallInteger)


class Citation(Base):
    """A directed citation between two dataset papers, from OpenAlex referenced_works (citing -> cited)."""

    __tablename__ = "citations"
    __table_args__ = (Index("ix_citations_cited", "cited_id"),)

    citing_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    cited_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    source: Mapped[str] = mapped_column(String(20), nullable=False, server_default="openalex")


class Tag(Base):
    """The CiteULike-a tag vocabulary (tags.dat); id = line number in the file."""

    __tablename__ = "tags"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    # "Social-Networks" and "social_networks" are both found by the filter "social networks".
    search_name: Mapped[str] = mapped_column(
        String(100), Computed("translate(lower(name), '-_', '  ')", persisted=True), index=True)


class PaperTag(Base):
    """item-tag.dat: tags pooled over ALL CiteULike users. Display and search only: the models never
    read this table, because it contains the tags of held-out (val/test) savers too."""

    __tablename__ = "paper_tags"

    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    tag_id: Mapped[int] = mapped_column(ForeignKey("tags.id", ondelete="CASCADE"), primary_key=True, index=True)


class InteractionOriginal(Base):
    __tablename__ = "interactions_original"
    __table_args__ = (one_of("split", SPLITS), Index("ix_interactions_original_paper", "paper_id"))

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    split: Mapped[str] = mapped_column(String(10), nullable=False)


class InteractionPortal(Base):
    __tablename__ = "interactions_portal"
    __table_args__ = (one_of("action", PORTAL_ACTIONS), Index("ix_interactions_portal_user", "user_id", "created_at"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), nullable=False)
    action: Mapped[str] = mapped_column(String(10), nullable=False)
    created_at: Mapped[datetime] = created_at_column()


class Feedback(Base):
    __tablename__ = "feedback"
    __table_args__ = (CheckConstraint("vote IN (-1, 1)", name="vote_allowed"), Index("ix_feedback_user", "user_id"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), nullable=False)
    vote: Mapped[int] = mapped_column(SmallInteger, nullable=False)    # +1 thumbs up, -1 thumbs down
    reason: Mapped[str | None] = mapped_column(String(300))           # "not interested because ..."
    strategy: Mapped[str | None] = mapped_column(String(30))
    mode: Mapped[str | None] = mapped_column(String(30))
    created_at: Mapped[datetime] = created_at_column()


class ExplanationRating(Base):
    __tablename__ = "explanation_ratings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), nullable=False)
    helpful: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = created_at_column()


class UserTag(Base):
    __tablename__ = "user_tags"
    __table_args__ = (UniqueConstraint("user_id", "paper_id", "tag"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), nullable=False)
    tag: Mapped[str] = mapped_column(String(100), nullable=False)
    created_at: Mapped[datetime] = created_at_column()


class UserInterest(Base):
    """A topic the user added or boosted (weight > 0) or muted (weight < 0)."""

    __tablename__ = "user_interests"
    __table_args__ = (CheckConstraint("weight <> 0", name="weight_not_zero"),)

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    taxonomy_node_id: Mapped[int] = mapped_column(ForeignKey("taxonomy_nodes.id", ondelete="CASCADE"), primary_key=True)
    weight: Mapped[float] = mapped_column(Float, nullable=False, server_default="1.0")


class ChatMessage(Base):
    """One message of a user's conversation with the Assistant (living dataset; the user can delete it).

    cited_ids: the papers the answer cites (after the citation post-check); tools_used: the tool calls
    of the turn (name, arguments, summary, duration); mode: "llm" or "extractive" for assistant rows.
    """

    __tablename__ = "chat_messages"
    __table_args__ = (one_of("role", CHAT_ROLES), Index("chat_messages_user_created", "user_id", "created_at"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    role: Mapped[str] = mapped_column(String(10), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    cited_ids: Mapped[list[int]] = mapped_column(ARRAY(Integer), nullable=False, server_default="{}")
    tools_used: Mapped[list[dict]] = mapped_column(JSONB, nullable=False, server_default="[]")
    mode: Mapped[str | None] = mapped_column(String(20), nullable=True)
    created_at: Mapped[datetime] = created_at_column()


class TokenAttribution(Base):
    """Cached Integrated Gradients result for one (paper, library paper) pair (engine/attribution.py).

    The attribution depends only on the two papers, not on the user, so it is shared by every user
    whose closest library paper is the same. result: similarity, baseline, IG delta and the
    attribution of every content word with its character offsets.
    """

    __tablename__ = "token_attributions"

    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    library_paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True)
    result: Mapped[dict] = mapped_column(JSONB, nullable=False)
    seconds: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = created_at_column()
