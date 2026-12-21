"""Pydantic request/response models: every input is validated before it reaches a route."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

Strategy = Literal["hybrid", "tfidf", "specter2", "itemknn", "als"]
Mode = Literal["interest", "diversity", "discovery", "trend", "cold_start"]


# ---------------------------------------------------------------------- auth
class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
    name: str | None = Field(default=None, max_length=200)
    institution: str | None = Field(default=None, max_length=200)

    @field_validator("password")
    @classmethod
    def fits_bcrypt(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("password must be at most 72 bytes (bcrypt limit)")
        return value


class LoginIn(BaseModel):
    email: str = Field(max_length=320)      # plain str: demo accounts use the reserved .local domain
    password: str = Field(max_length=128)


class RefreshIn(BaseModel):
    refresh_token: str


class TokenOut(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


# ----------------------------------------------------------------- user/profile
class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    role: str
    name: str | None
    institution: str | None
    dataset_user_id: int | None
    created_at: datetime


class UserPatch(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    institution: str | None = Field(default=None, max_length=200)


class InterestIn(BaseModel):
    node_id: int
    weight: float = Field(default=1.0, gt=0, le=10)


class InterestsIn(BaseModel):
    interests: list[InterestIn] = Field(max_length=50)


class InterestOut(BaseModel):
    node_id: int
    name: str
    level: str
    weight: float


# --------------------------------------------------------------------- papers
class TopicOut(BaseModel):
    id: int
    name: str
    parent_id: int
    parent_name: str


class PaperBrief(BaseModel):
    id: int
    title: str
    year: int | None = None
    venue: str | None = None
    doc_type: str | None = None
    is_retracted: bool | None = None
    topic: TopicOut | None = None


class PaperDetail(PaperBrief):
    abstract: str | None
    cited_by: int | None
    openalex_id: str | None
    n_savers_train: int
    in_library: bool
    tags: list[dict]


class SearchOut(BaseModel):
    query: str | None
    total: int
    results: list[PaperBrief]


class SimilarOut(BaseModel):
    paper_id: int
    similar: list[dict]


class LibraryEntry(BaseModel):
    paper: PaperBrief
    source: Literal["dataset", "portal"]


class LibraryOut(BaseModel):
    size: int
    papers: list[LibraryEntry]


# ------------------------------------------------------------ recommendations
class RuleOut(BaseModel):
    rule_id: str
    sentence: str
    evidence: dict | None = None


class RecommendationOut(BaseModel):
    rank: int
    paper: PaperBrief
    final_score: float
    components: dict[str, float]
    reason: str
    explanations: list[RuleOut]


class RecommendationsOut(BaseModel):
    user_id: int
    strategy: Strategy
    mode: Mode
    library_size: int
    excluded_downvoted: int
    items: list[RecommendationOut]


class ExplanationOut(BaseModel):
    paper: PaperBrief
    strategy: Strategy
    mode: Mode
    final_score: float
    components: dict[str, float]
    contribution_share: dict[str, float]
    in_candidates: bool
    rules: list[RuleOut]
    llm_sentence: str | None = None   # a later stage adds an LLM rewording of the rule sentences


# ---------------------------------------------------------- living dataset
class FeedbackIn(BaseModel):
    paper_id: int
    vote: Literal[-1, 1]
    reason: str | None = Field(default=None, max_length=300)
    strategy: Strategy | None = None
    mode: Mode | None = None


class RatingIn(BaseModel):
    helpful: bool


class TagIn(BaseModel):
    paper_id: int
    tag: str = Field(min_length=1, max_length=100)

    @field_validator("tag")
    @classmethod
    def normalise(cls, value: str) -> str:
        value = " ".join(value.strip().lower().split())
        if not value:
            raise ValueError("tag is empty")
        return value


class CreatedOut(BaseModel):
    id: int
    created_at: datetime
