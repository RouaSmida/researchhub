"""FastAPI application: middleware, rate limits, the engine lifespan, and the /api/v1 routers.

Run from the repository root (see backend/README.md):
    .venv/bin/uvicorn backend.app.main:app --reload
Swagger UI: http://localhost:8000/docs  (click "Authorize" and paste an access token)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from backend.app.api import attribution, auth, chat, insights, living, metrics, papers, recommendations, system, taxonomy, users
from backend.app.core.config import get_settings
from backend.app.core.limiter import enforce_rate_limit, limiter
from backend.app.core.middleware import LatencyMiddleware
from backend.app.db.session import check_connection_budget

API_PREFIX = "/api/v1"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load every engine artifact ONCE, before the first request; requests only score vectors."""
    settings = get_settings()
    if not settings.rate_limit_enabled:
        logging.getLogger(__name__).warning("RATE LIMITING IS OFF (RATE_LIMIT_ENABLED=false): load tests only")
    check_connection_budget()
    app.state.engine = None
    if settings.load_engine:
        from backend.app.services.engine import EngineService  # heavy imports only when needed
        app.state.engine = EngineService()
    yield
    app.state.engine = None


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="ResearchHub API",
        version="0.5.0",
        description="Explainable research-paper recommendations on CiteULike-a. "
                    "Log in with POST /api/v1/auth/login, then click Authorize and paste the access token.",
        lifespan=lifespan,
        dependencies=[Depends(enforce_rate_limit)],   # 60/minute per user on every route
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    # Starlette runs the middleware added LAST first: latency wraps everything, then CORS.
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"], expose_headers=["X-Response-Time"])
    app.add_middleware(LatencyMiddleware)
    for module in (system, auth, users, papers, recommendations, attribution, living, taxonomy, metrics, insights, chat):
        app.include_router(module.router, prefix=API_PREFIX)
    return app


app = create_app()
