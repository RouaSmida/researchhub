"""The API refuses to start when its worker pools cannot fit in PostgreSQL's max_connections."""

from __future__ import annotations

import pytest


def test_the_docker_default_fits_and_an_oversized_setting_is_refused(monkeypatch):
    from backend.app.core.config import get_settings
    from backend.app.db import session

    settings = get_settings()
    # Docker default: 4 workers x (10 + 5) = 60 <= 100 - 3 superuser - 20 reserved
    assert session.connections_needed(4, settings.db_pool_size, settings.db_max_overflow) == 60
    monkeypatch.setattr(settings, "api_workers", 4)
    session.check_connection_budget()                     # does not raise

    monkeypatch.setattr(settings, "api_workers", 8)       # 8 x 15 = 120 > 77
    with pytest.raises(RuntimeError, match="database connections"):
        session.check_connection_budget()
