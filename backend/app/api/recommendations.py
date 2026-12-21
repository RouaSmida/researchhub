"""GET /recommendations, GET /explanations/{paper_id}, GET /xai/compare."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from backend.app.api.deps import DbSession, Engine, get_paper_or_404, paper_briefs
from backend.app.api.schemas import (
    EvidencePaper, ExplainedRuleOut, ExplanationOut, Mode, RecommendationOut, RecommendationsOut, RuleOut, Strategy,
)
from backend.app.core.security import CurrentUser
from backend.app.db.models import ExplanationRating, Paper, User
from backend.app.services.library import user_context
from engine.reranker import Filters

router = APIRouter(tags=["recommendations"])


@router.get("/recommendations", response_model=RecommendationsOut)
def recommendations(
    user: CurrentUser,
    db: DbSession,
    engine: Engine,
    strategy: Strategy = "hybrid",
    mode: Mode = "interest",
    explore: Annotated[float, Query(ge=0, le=1, description="diversity mode: 0 = relevance only; MMR lambda = 1 - explore")] = 0.3,
    trend: Annotated[float, Query(ge=0, le=1, description="trend mode: weight beta of the trend score")] = 0.0,
    year_from: int | None = None,
    year_to: int | None = None,
    type: str | None = None,
    exclude_retracted: bool = False,
    k: Annotated[int, Query(ge=1, le=50)] = 10,
):
    """Top-k papers, each with its contribution bar (components) and the rule sentences explaining it.

    Without a library the user gets cold_start recommendations from their chosen interests.
    """
    context = user_context(db, user, engine)
    filters = Filters(year_min=year_from, year_max=year_to, doc_types=[type] if type else None,
                      exclude_retracted=exclude_retracted)
    items, used_mode = engine.recommend(context, k=k, strategy=strategy, mode=mode, explore_lambda=1.0 - explore,
                                        trend_beta=trend, filters=filters)
    briefs = paper_briefs(db, engine, [item.paper_id for item in items])
    results = []
    for rank, item in enumerate(items, start=1):
        explanation = engine.explain(context, item)
        results.append(RecommendationOut(
            rank=rank, paper=briefs[item.paper_id], final_score=round(item.final_score, 4),
            components={key: round(value, 4) for key, value in item.components.items()}, reason=item.reason,
            explanations=[RuleOut(rule_id=rule.rule_id, sentence=rule.sentence) for rule in explanation.rules],
            my_vote=context.votes.get(item.paper_id),
        ))
    return RecommendationsOut(user_id=user.id, strategy=strategy, mode=used_mode, library_size=len(context.library),
                              excluded_downvoted=len(context.excluded), items=results)


def evidence_paper_ids(evidence: dict) -> list[int]:
    """The library papers named in a rule's evidence (similar_paper has one, citation can have several)."""
    single = evidence.get("library_paper_id")
    return list(evidence.get("library_paper_ids", [])) if single is None else [single]


@router.get("/explanations/{paper_id}", response_model=ExplanationOut)
def explanation(paper_id: int, user: CurrentUser, db: DbSession, engine: Engine,
                strategy: Strategy = "hybrid", mode: Mode = "interest"):
    """Full evidence for one paper: every rule with its data and library papers, and the contribution bar."""
    get_paper_or_404(db, paper_id)
    if paper_id >= engine.n_papers:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no engine vectors for this paper yet")
    context = user_context(db, user, engine)
    result, in_candidates = engine.explain_paper(context, paper_id, strategy, mode)
    total = sum(result.components.values())
    shares = {key: round(value / total, 4) if total > 0 else 0.0 for key, value in result.components.items()}
    evidence_ids = [evidence_paper_ids(rule.evidence) for rule in result.rules]
    titles = dict(db.execute(select(Paper.id, Paper.title).where(Paper.id.in_({p for ids in evidence_ids for p in ids}))).all())
    my_rating = db.scalar(select(ExplanationRating.helpful)
                          .where(ExplanationRating.user_id == user.id, ExplanationRating.paper_id == paper_id)
                          .order_by(ExplanationRating.created_at.desc(), ExplanationRating.id.desc()).limit(1))
    return ExplanationOut(
        paper=paper_briefs(db, engine, [paper_id])[paper_id], strategy=strategy, mode=result.mode,
        final_score=round(result.final_score, 4), components={k: round(v, 4) for k, v in result.components.items()},
        contribution_share=shares, in_candidates=in_candidates,
        in_library=bool(np.isin(paper_id, context.library)), my_rating=my_rating,
        rules=[ExplainedRuleOut(rule_id=rule.rule_id, sentence=rule.sentence, evidence=rule.evidence,
                                evidence_papers=[EvidencePaper(id=p, title=titles[p]) for p in ids])
               for rule, ids in zip(result.rules, evidence_ids)],
    )


@router.get("/xai/compare")
def xai_compare(user: CurrentUser, db: DbSession, engine: Engine,
                user_id: Annotated[int | None, Query(description="defaults to yourself; others need admin")] = None,
                k: Annotated[int, Query(ge=1, le=50)] = 10):
    """XAI Lab: the top-k of TF-IDF, SPECTER2, ItemKNN, ALS and the Hybrid, with pairwise Jaccard overlap."""
    target = user
    if user_id is not None and user_id != user.id:
        if user.role != "admin":
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail="only admins can compare other users")
        target = db.get(User, user_id)
        if target is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"user {user_id} not found")
    context = user_context(db, target, engine)
    comparison = engine.compare(context, k)
    all_ids = sorted({p for papers in comparison["lists"].values() for p in papers})
    briefs = paper_briefs(db, engine, all_ids)
    return {
        "user_id": target.id,
        "library_size": len(context.library),
        "k": k,
        "lists": {name: [briefs[p].model_dump() for p in papers] for name, papers in comparison["lists"].items()},
        "overlap": comparison["overlap"],
        "paper_in_n_lists": {str(p): n for p, n in comparison["paper_in_n_lists"].items()},
        "note": comparison.get("note"),
    }
