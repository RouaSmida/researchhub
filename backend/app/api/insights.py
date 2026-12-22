"""GET /insights/{name}: the precomputed dashboard data of the Insights page (artifacts/insights/*.json).

The files are written offline by pipeline/build_insights.py; the API only serves them. Only the
names below exist, so a request can never read another file. Signed-in users only.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException, status

from backend.app.core.security import CurrentUser
from engine.data import ARTIFACTS_DIR

INSIGHTS_DIR = ARTIFACTS_DIR / "insights"
InsightName = Literal["eda_summary", "trends_by_year", "emerging", "trend_backtest", "taxonomy_sunburst",
                      "research_map", "bubble_distribution", "metrics_summary"]

router = APIRouter(prefix="/insights", tags=["insights"])


@lru_cache(maxsize=16)
def read_insight(name: str) -> dict:
    """One insights file, read once per API process (the files change only when the pipeline reruns)."""
    return json.loads((INSIGHTS_DIR / f"{name}.json").read_text())


@router.get("/{name}")
def insight(name: InsightName, user: CurrentUser) -> dict:
    if not (INSIGHTS_DIR / f"{name}.json").exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"{name}.json not built: run pipeline/build_insights.py")
    return read_insight(name)
