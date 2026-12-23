"""GET /recommendations, GET /explanations/{paper_id}, GET /xai/compare, GET /xai/papers/{paper_id}."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from backend.app.api.deps import DbSession, Engine, TargetUser, get_paper_or_404, paper_briefs
from backend.app.api.schemas import (
    CompareOut, EvidencePaper, ExplainedRuleOut, ExplanationOut, Mode, PaperComparisonOut, RecommendationOut,
    RecommendationsOut, RuleOut, Strategy, StrategyViewOut,
)
from backend.app.core.security import CurrentUser
from backend.app.db.models import ExplanationRating, Paper
from backend.app.services.library import user_context
from engine.explainer import STRATEGY_RULES, RuleHit
from engine.reranker import Filters

router = APIRouter(tags=["recommendations"])


@router.get("/recommendations", response_model=RecommendationsOut)
def recommendations(
    user: TargetUser,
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
    venue_tier: Annotated[int | None, Query(ge=1, le=4, description="venue rank at least: 1 = A*/Q1, 2 = A/Q2, "
                                                                     "3 = B/Q3, 4 = C/Q4 (unranked papers are left out)")] = None,
    k: Annotated[int, Query(ge=1, le=50)] = 10,
):
    """Top-k papers, each with its contribution bar (components) and the rule sentences explaining it.

    Without a library the user gets cold_start recommendations from their chosen interests.
    """
    context = user_context(db, user, engine)
    filters = Filters(year_min=year_from, year_max=year_to, doc_types=[type] if type else None,
                      exclude_retracted=exclude_retracted, max_venue_tier=venue_tier)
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


def explained_rules(db: DbSession, rules: list[RuleHit]) -> list[ExplainedRuleOut]:
    """The rules with the titles of the library papers they point to."""
    evidence_ids = [evidence_paper_ids(rule.evidence) for rule in rules]
    wanted = {paper_id for ids in evidence_ids for paper_id in ids}
    titles = dict(db.execute(select(Paper.id, Paper.title).where(Paper.id.in_(wanted))).all())
    return [ExplainedRuleOut(rule_id=rule.rule_id, sentence=rule.sentence, evidence=rule.evidence,
                             evidence_papers=[EvidencePaper(id=p, title=titles[p]) for p in ids])
            for rule, ids in zip(rules, evidence_ids)]


def engine_paper_or_404(db: DbSession, engine: Engine, paper_id: int) -> None:
    get_paper_or_404(db, paper_id)
    if paper_id >= engine.n_papers:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no engine vectors for this paper yet")


@router.get("/explanations/{paper_id}", response_model=ExplanationOut)
def explanation(paper_id: int, user: CurrentUser, db: DbSession, engine: Engine,
                strategy: Strategy = "hybrid", mode: Mode = "interest"):
    """Full evidence for one paper: every rule with its data and library papers, and the contribution bar."""
    engine_paper_or_404(db, engine, paper_id)
    context = user_context(db, user, engine)
    result, in_candidates = engine.explain_paper(context, paper_id, strategy, mode)
    total = sum(result.components.values())
    shares = {key: round(value / total, 4) if total > 0 else 0.0 for key, value in result.components.items()}
    my_rating = db.scalar(select(ExplanationRating.helpful)
                          .where(ExplanationRating.user_id == user.id, ExplanationRating.paper_id == paper_id)
                          .order_by(ExplanationRating.created_at.desc(), ExplanationRating.id.desc()).limit(1))
    return ExplanationOut(
        paper=paper_briefs(db, engine, [paper_id])[paper_id], strategy=strategy, mode=result.mode,
        final_score=round(result.final_score, 4), components={k: round(v, 4) for k, v in result.components.items()},
        contribution_share=shares, in_candidates=in_candidates,
        in_library=bool(np.isin(paper_id, context.library)), my_rating=my_rating,
        rules=explained_rules(db, result.rules),
    )


@router.get("/xai/compare", response_model=CompareOut)
def xai_compare(user: TargetUser, db: DbSession, engine: Engine, k: Annotated[int, Query(ge=1, le=50)] = 10):
    """XAI Lab: the top-k of TF-IDF, SPECTER2, ItemKNN, ALS and the Hybrid, with pairwise Jaccard overlap."""
    context = user_context(db, user, engine)
    comparison = engine.compare(context, k)
    all_ids = sorted({p for papers in comparison["lists"].values() for p in papers})
    briefs = paper_briefs(db, engine, all_ids)
    return CompareOut(
        user_id=user.id, library_size=len(context.library), k=k,
        lists={name: [briefs[p] for p in papers] for name, papers in comparison["lists"].items()},
        overlap=comparison["overlap"],
        paper_in_n_lists={str(p): n for p, n in comparison["paper_in_n_lists"].items()},
        note=comparison.get("note"),
    )


@router.get("/xai/papers/{paper_id}", response_model=PaperComparisonOut)
def xai_paper(paper_id: int, user: TargetUser, db: DbSession, engine: Engine):
    """XAI Lab: how every strategy ranks one paper, with the rule on its kind of evidence and the hybrid's bar."""
    engine_paper_or_404(db, engine, paper_id)
    context = user_context(db, user, engine)
    ranks, explanation = engine.strategy_ranks(context, paper_id)
    rules = explained_rules(db, explanation.rules)
    views = [
        StrategyViewOut(strategy=key, rank=rank,
                        rules=[rule for rule in rules if key == "hybrid" or rule.rule_id == STRATEGY_RULES[key]])
        for key, rank in ranks.items()
    ]
    return PaperComparisonOut(
        paper=paper_briefs(db, engine, [paper_id])[paper_id], user_id=user.id,
        in_library=bool(np.isin(paper_id, context.library)), strategies=views,
        components={key: round(value, 4) for key, value in explanation.components.items()},
    )
