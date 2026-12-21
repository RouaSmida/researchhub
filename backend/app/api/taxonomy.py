"""GET /taxonomy, GET /metadata/status and GET /trends, from the current topic provider (k-means now, OpenAlex later)."""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from fastapi import APIRouter, Query
from sqlalchemy import func, select

from backend.app.api.deps import DbSession, Engine
from backend.app.api.schemas import MetadataStatus, TaxonomyOut
from backend.app.core.security import CurrentUser
from backend.app.db.models import Paper, PaperAuthor, TaxonomyNode
from engine.reranker import ZeroTrendProvider

router = APIRouter(tags=["taxonomy"])


@router.get("/taxonomy", response_model=TaxonomyOut)
def taxonomy(user: CurrentUser, db: DbSession, engine: Engine):
    """The topic tree (fields -> subfields) with paper counts; node ids are used by /profile/interests."""
    nodes = db.scalars(select(TaxonomyNode).where(TaxonomyNode.source == engine.topics.source)
                       .order_by(TaxonomyNode.level, TaxonomyNode.external_id)).all()
    children: dict[int, list[dict]] = {}
    fields = []
    for node in nodes:
        if node.level == "subfield":
            children.setdefault(node.parent_id, []).append(
                {"node_id": node.id, "topic_id": node.external_id, "name": node.name, "level": node.level,
                 "n_papers": int(engine.topic_sizes.get(node.external_id, 0))})
    for node in nodes:
        if node.level == "field":
            subfields = sorted(children.get(node.id, []), key=lambda child: -child["n_papers"])
            fields.append({"node_id": node.id, "name": node.name, "level": node.level,
                           "n_papers": sum(child["n_papers"] for child in subfields), "children": subfields})
    return {"source": engine.topics.source, "fields": sorted(fields, key=lambda f: -f["n_papers"])}


@router.get("/metadata/status", response_model=MetadataStatus)
def metadata_status(user: CurrentUser, db: DbSession, engine: Engine):
    """Tells the UI which filters and sliders work, so it can switch them on by itself after enrichment.

    A filter counts as available only if the re-ranker received that column: rows in the
    database alone would show an enabled filter that changes nothing.
    """
    reranker = engine.rerankers["hybrid"]
    columns = set() if reranker.metadata is None else set(reranker.metadata.columns)
    year_min, year_max = db.execute(select(func.min(Paper.year), func.max(Paper.year))).one()
    doc_types = db.scalars(select(Paper.doc_type).where(Paper.doc_type.is_not(None))
                           .group_by(Paper.doc_type).order_by(func.count().desc())).all()
    return MetadataStatus(
        authors=db.scalar(select(PaperAuthor.paper_id).limit(1)) is not None,
        years=year_min is not None and "publication_year" in columns, year_min=year_min, year_max=year_max,
        doc_types=list(doc_types) if "doc_type" in columns else [],
        retractions="is_retracted" in columns,
        trends=not isinstance(reranker.trend_provider, ZeroTrendProvider),
    )


@router.get("/trends")
def trends(user: CurrentUser, engine: Engine,
           level: Literal["subfield", "field"] = "subfield",
           top: Annotated[int, Query(ge=1, le=100)] = 10):
    """Trend score per topic from the reranker's trend provider.

    Until OpenAlex publication years arrive the provider is the zero stub, so every score is 0
    and no yearly series exists yet; the endpoint shape stays the same when real data lands.
    """
    provider = engine.rerankers["hybrid"].trend_provider
    topic_ids = np.array(sorted(engine.topics.topic_parent), dtype=np.int64)
    scores = provider.topic_trend(topic_ids)
    rows = [{"topic_id": int(t), "name": engine.topics.topic_name(t), "parent_id": engine.topics.topic_parent[int(t)],
             "n_papers": int(engine.topic_sizes.get(int(t), 0)), "trend_score": float(s), "series": []}
            for t, s in zip(topic_ids, scores)]
    if level == "field":
        merged: dict[int, dict] = {}
        for row in rows:
            entry = merged.setdefault(row["parent_id"], {
                "field_id": row["parent_id"], "name": engine.topics.parent_names.get(row["parent_id"], ""),
                "n_papers": 0, "trend_score": 0.0, "series": []})
            entry["n_papers"] += row["n_papers"]
            entry["trend_score"] += row["trend_score"] * row["n_papers"]
        for entry in merged.values():
            entry["trend_score"] = entry["trend_score"] / entry["n_papers"] if entry["n_papers"] else 0.0
        rows = list(merged.values())
    rows.sort(key=lambda r: (-r["trend_score"], -r["n_papers"]))
    return {"source": engine.topics.source, "provider": type(provider).__name__, "level": level,
            "note": "trend scores are 0 until publication years arrive from OpenAlex", "topics": rows[:top]}
