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
    research_statement: str | None
    dataset_user_id: int | None
    created_at: datetime


class UserPatch(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    institution: str | None = Field(default=None, max_length=200)
    research_statement: str | None = Field(default=None, max_length=500,
                                           description="one sentence about your research, used for cold start")

    @field_validator("research_statement")
    @classmethod
    def blank_is_none(cls, value: str | None) -> str | None:
        return (" ".join(value.split()) or None) if value else None


class InterestIn(BaseModel):
    node_id: int
    weight: float = Field(default=1.0, ge=-1, le=5, description="> 0 adds or boosts the topic, < 0 mutes it")

    @field_validator("weight")
    @classmethod
    def not_zero(cls, value: float) -> float:
        if value == 0:
            raise ValueError("weight must be > 0 (boost) or < 0 (mute); use DELETE to forget a topic")
        return value


class WeightIn(InterestIn):
    node_id: int | None = None     # the node is in the URL


class InterestsIn(BaseModel):
    interests: list[InterestIn] = Field(max_length=50)


class InterestOut(BaseModel):
    node_id: int
    name: str
    level: str
    weight: float
    status: Literal["boosted", "muted"]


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
    # External venue quality (CORE A*-C / SJR Q1-Q4) and its edition; None = no rank (show nothing).
    venue_rank: str | None = None
    venue_rank_source: str | None = None
    topic: TopicOut | None = None
    topic_inferred: bool = False   # True: the subfield was guessed from SPECTER2 neighbours (no OpenAlex topic)
    authors: list[str] = []        # in author order (OpenAlex); empty when the paper was not matched
    top_tags: list[str] = []       # up to 3: tags added in the portal first, then the most used dataset tags


class TagCount(BaseModel):
    tag: str
    count: int


class PaperDetail(PaperBrief):
    abstract: str | None
    cited_by: int | None
    openalex_id: str | None
    doi: str | None = None
    venue_type: str | None = None
    openalex_topic: str | None = None   # the fine OpenAlex topic (below the subfield), when given
    domain: str | None = None
    n_savers_train: int
    in_library: bool
    dataset_tags: list[str]     # CiteULike-a tags, most used first
    tags: list[TagCount]        # tags added in the portal, with counts
    my_vote: Literal[-1, 1] | None = None


class SearchOut(BaseModel):
    query: str | None
    total: int
    results: list[PaperBrief]


class SimilarPaper(BaseModel):
    paper: PaperBrief
    similarity: float


class SimilarOut(BaseModel):
    paper_id: int
    similar: list[SimilarPaper]


class CitationLink(BaseModel):
    paper: PaperBrief
    # Seen from the requested paper: "cites" (it cites this one), "cited_by" (this one cites it),
    # "both", or "unknown" (a CiteULike-a link OpenAlex gives no direction for).
    direction: Literal["cites", "cited_by", "both", "unknown"]


class CitationsOut(BaseModel):
    """Citation links: CiteULike-a's undirected links plus OpenAlex referenced_works (directed)."""

    paper_id: int
    total: int
    n_directed: int
    links: list[CitationLink]      # directed first, then the most saved first


class LibraryEntry(BaseModel):
    paper: PaperBrief
    source: Literal["dataset", "portal"]
    saved_at: datetime | None = None     # only known for papers saved in the portal


class LibraryOut(BaseModel):
    size: int
    papers: list[LibraryEntry]


# ------------------------------------------------------------------- taxonomy
class TaxonomySubfield(BaseModel):
    node_id: int
    topic_id: int
    name: str
    level: str
    n_papers: int


class TaxonomyField(BaseModel):
    node_id: int
    name: str
    level: str
    n_papers: int
    domain: str | None = None      # OpenAlex only: the domain above the field
    children: list[TaxonomySubfield]


class TaxonomyOut(BaseModel):
    source: str
    fields: list[TaxonomyField]


class MetadataStatus(BaseModel):
    """Which optional data the feed controls can really use (all False before the OpenAlex enrichment)."""

    authors: bool
    years: bool
    year_min: int | None
    year_max: int | None
    doc_types: list[str]
    venue_types: list[str] = []
    retractions: bool
    n_retracted: int = 0
    venue_ranks: bool = False      # the "venue rank >= ..." filter works (ranks loaded in the engine)
    n_venue_ranked: int = 0
    trends: bool


# ------------------------------------------------------------ recommendations
class EvidencePaper(BaseModel):
    id: int
    title: str


class RuleOut(BaseModel):
    rule_id: str
    sentence: str
    evidence: dict | None = None


class ExplainedRuleOut(RuleOut):
    evidence_papers: list[EvidencePaper]     # the library papers the rule points to


class RecommendationOut(BaseModel):
    rank: int
    paper: PaperBrief
    final_score: float
    components: dict[str, float]
    reason: str
    explanations: list[RuleOut]
    my_vote: Literal[-1, 1] | None = None     # the user's latest vote on this paper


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
    in_library: bool
    rules: list[ExplainedRuleOut]
    my_rating: bool | None = None     # the user's latest answer to "was this explanation helpful?"
    llm_sentence: str | None = None   # a later stage adds an LLM rewording of the rule sentences


# -------------------------------------------------------------------- XAI Lab
class OverlapOut(BaseModel):
    a: str
    b: str
    jaccard: float
    shared: list[int]      # paper ids in both lists


class CompareOut(BaseModel):
    """The top-k of every strategy for one user. Topic boosts are left out, so only the strategies differ."""

    user_id: int
    library_size: int
    k: int
    lists: dict[str, list[PaperBrief]]     # keys: TF-IDF, SPECTER2, ItemKNN, ALS, Hybrid
    overlap: list[OverlapOut]
    paper_in_n_lists: dict[str, int]
    note: str | None = None


class StrategyViewOut(BaseModel):
    strategy: Strategy
    rank: int | None                       # None: not among the papers this strategy proposes
    rules: list[ExplainedRuleOut]          # single strategies: the rule on their kind of evidence; hybrid: all


class PaperComparisonOut(BaseModel):
    paper: PaperBrief
    user_id: int
    in_library: bool
    strategies: list[StrategyViewOut]
    components: dict[str, float]           # the hybrid's contribution bar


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


class ContributionsOut(BaseModel):
    """What one user added to the living dataset; each paper counts once per kind of action."""

    saves: int
    votes: int
    tags: int
    ratings: int


class CreatedOut(BaseModel):
    id: int
    created_at: datetime
