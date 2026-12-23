"""GET /taxonomy, GET /metadata/status and GET /trends, from the current topic provider (OpenAlex by default)."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from backend.app.api.deps import DbSession, Engine
from backend.app.api.schemas import MetadataStatus, TaxonomyOut
from backend.app.core.security import CurrentUser
from backend.app.db.models import Paper, PaperAuthor, TaxonomyNode
from engine.reranker import ZeroTrendProvider

router = APIRouter(tags=["taxonomy"])
N_SERIES_TOPICS = 5     # /trends: the fine OpenAlex topics shown under each subfield


@router.get("/taxonomy", response_model=TaxonomyOut)
def taxonomy(user: CurrentUser, db: DbSession, engine: Engine):
    """The engine's topic tree, fields -> subfields, with paper counts (inferred subfields included).

    With OpenAlex topics each field also names its domain. Node ids are used by /profile/interests
    and by the search filter `field`.
    """
    source = engine.topics.source
    nodes = db.scalars(select(TaxonomyNode).where(TaxonomyNode.source == source, TaxonomyNode.level != "topic")
                       .order_by(TaxonomyNode.level, TaxonomyNode.external_id)).all()
    by_id = {node.id: node for node in nodes}
    children: dict[int, list[dict]] = {}
    for node in nodes:
        if node.level == "subfield":
            children.setdefault(node.parent_id, []).append(
                {"node_id": node.id, "topic_id": node.external_id, "name": node.name, "level": node.level,
                 "n_papers": int(engine.topic_sizes.get(node.external_id, 0))})
    fields = []
    for node in nodes:
        if node.level == "field":
            subfields = sorted((c for c in children.get(node.id, []) if c["n_papers"] > 0), key=lambda c: -c["n_papers"])
            domain = by_id.get(node.parent_id) if node.parent_id else None
            fields.append({"node_id": node.id, "name": node.name, "level": node.level,
                           "domain": domain.name if domain else None,
                           "n_papers": sum(child["n_papers"] for child in subfields), "children": subfields})
    return {"source": source, "fields": sorted((f for f in fields if f["n_papers"] > 0), key=lambda f: -f["n_papers"])}


@router.get("/metadata/status", response_model=MetadataStatus)
def metadata_status(user: CurrentUser, db: DbSession, engine: Engine):
    """Tells the UI which filters and sliders work, so it switches them on by itself after enrichment.

    A recommendation filter counts as available only if the re-ranker received that column: rows in
    the database alone would show an enabled filter that changes nothing.
    """
    reranker = engine.rerankers["hybrid"]
    columns = set() if reranker.metadata is None else set(reranker.metadata.columns)
    year_min, year_max = db.execute(select(func.min(Paper.year), func.max(Paper.year))).one()
    doc_types = db.scalars(select(Paper.doc_type).where(Paper.doc_type.is_not(None))
                           .group_by(Paper.doc_type).order_by(func.count().desc())).all()
    venue_types = db.scalars(select(Paper.venue_type).where(Paper.venue_type.is_not(None))
                             .group_by(Paper.venue_type).order_by(func.count().desc())).all()
    n_retracted = db.scalar(select(func.count()).select_from(Paper).where(Paper.is_retracted.is_(True))) or 0
    n_venue_ranked = db.scalar(select(func.count()).select_from(Paper).where(Paper.venue_rank.is_not(None))) or 0
    trend_range = engine.trend_payload["year_range"] if engine.trend_payload else None
    return MetadataStatus(
        authors=db.scalar(select(PaperAuthor.paper_id).limit(1)) is not None,
        years=year_min is not None and "publication_year" in columns,
        # The slider spans the effective range of the trends; a filter year outside it stays allowed.
        year_min=trend_range[0] if trend_range else year_min, year_max=trend_range[1] if trend_range else year_max,
        doc_types=list(doc_types) if "doc_type" in columns else [],
        venue_types=list(venue_types),
        retractions="is_retracted" in columns, n_retracted=int(n_retracted),
        venue_ranks="venue_rank" in columns and n_venue_ranked > 0, n_venue_ranked=int(n_venue_ranked),
        trends=not isinstance(reranker.trend_provider, ZeroTrendProvider),
    )


@router.get("/trends")
def trends(user: CurrentUser, engine: Engine,
           level: Literal["subfield", "field"] = "subfield",
           top: Annotated[int, Query(ge=1, le=200)] = 10,
           sort: Literal["trend", "size"] = "trend"):
    """Papers per publication year and the trend score, per OpenAlex subfield or field.

    CiteULike-a has no save timestamps, so a trend is the growth of a subfield among the dataset's
    papers by publication year (engine/trends.py). Subfields: the `top` by trend score (or size),
    each with its yearly series, saves per paper year and its largest fine topics.
    """
    payload = engine.trend_payload
    if payload is None:
        return {"source": engine.topics.source, "available": False, "level": level, "year_range": None, "window": None,
                "note": "trends need the OpenAlex topic provider (RESEARCHHUB_TOPIC_SOURCE=openalex)",
                "emerging": [], "topics": []}
    rows = payload["subfields"] if level == "subfield" else payload["fields"]
    if sort == "size":
        rows = sorted(rows, key=lambda r: -r["n_papers"])
    else:
        rows = sorted(rows, key=lambda r: (r["trend_score"] is None, -(r["trend_score"] or 0), -r["n_papers"]))
    fine_by_subfield: dict[int, list[dict]] = {}
    for fine in payload["topics"]:
        fine_by_subfield.setdefault(fine["parent_id"], []).append(fine)
    shown = []
    for row in rows[:top]:
        entry = dict(row)
        if level == "subfield":
            biggest = sorted(fine_by_subfield.get(row["id"], []), key=lambda f: -f["n_papers"])[:N_SERIES_TOPICS]
            entry["fine_topics"] = [{"id": f["id"], "name": f["name"], "n_papers": f["n_papers"], "series": f["series"]}
                                    for f in biggest]
        shown.append(entry)
    by_id = {row["id"]: row for row in payload["subfields"]}
    emerging = [{"id": i, "name": by_id[i]["name"], "parent_name": by_id[i]["parent_name"],
                 "trend_score": by_id[i]["trend_score"], "growth": by_id[i]["growth"], "support": by_id[i]["support"]}
                for i in payload["emerging_subfield_ids"]]
    return {"source": engine.topics.source, "available": True, "level": level,
            "year_range": payload["year_range"], "window": payload["window"],
            "papers_per_year": {y: n for y, n in payload["papers_per_year_all"].items()
                                if payload["year_range"][0] <= int(y) <= payload["year_range"][1]},
            "note": payload["source"], "emerging": emerging, "topics": shown}
