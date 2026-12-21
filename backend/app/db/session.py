"""One SQLAlchemy engine per process and a session per request (get_db dependency).

Pool sizing: each uvicorn worker is a separate process with its own pool of db_pool_size connections
(+ db_max_overflow under bursts). check_connection_budget() runs at startup and refuses to start when
api_workers x (pool + overflow) does not fit in PostgreSQL's max_connections, minus the superuser
reserve and db_reserved_connections for other clients.
With 1 worker the old 10 + 10 pool was not the limit: requests queued behind the single process's CPU
while holding connections, until the pool timed out (see reports/performance.json, "throughput").
"""

from __future__ import annotations

from collections.abc import Iterator

import logging

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)
_settings = get_settings()
engine = create_engine(_settings.database_url, pool_pre_ping=True, pool_size=_settings.db_pool_size,
                       max_overflow=_settings.db_max_overflow, pool_timeout=_settings.db_pool_timeout_seconds)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """A session for one request, always closed afterwards."""
    with SessionLocal() as session:
        yield session


def connections_needed(workers: int, pool_size: int, max_overflow: int) -> int:
    """The most connections the API can hold at once: one pool per worker process."""
    return workers * (pool_size + max_overflow)


def check_connection_budget() -> None:
    """Refuse to start if every worker's full pool cannot fit in the server's connection limit."""
    settings = get_settings()
    needed = connections_needed(settings.api_workers, settings.db_pool_size, settings.db_max_overflow)
    try:
        with engine.connect() as connection:
            max_connections = int(connection.execute(text("SHOW max_connections")).scalar_one())
            superuser = int(connection.execute(text("SHOW superuser_reserved_connections")).scalar_one())
    except Exception as error:   # database down: the routes will report it; nothing to size against
        logger.warning("connection budget not checked (database unreachable: %s)", type(error).__name__)
        return
    available = max_connections - superuser - settings.db_reserved_connections
    if needed > available:
        raise RuntimeError(
            f"{settings.api_workers} workers x ({settings.db_pool_size} + {settings.db_max_overflow}) = {needed} "
            f"database connections, but only {available} are available (max_connections {max_connections} - "
            f"{superuser} superuser - {settings.db_reserved_connections} reserved). Lower API_WORKERS, DB_POOL_SIZE "
            f"or DB_MAX_OVERFLOW, or raise max_connections.")
    logger.info("database connections: %d workers x (%d + %d) = %d of %d available", settings.api_workers,
                settings.db_pool_size, settings.db_max_overflow, needed, available)
