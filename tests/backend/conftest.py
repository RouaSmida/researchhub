"""Backend test setup: a separate PostgreSQL database (TEST_DATABASE_URL), migrated and seeded once.

The app is pointed at the test database BEFORE it is imported (settings are read at import),
so the development data is never touched. Portal tables are emptied at the start of the session;
each test then creates its own users. Every test is skipped if the test database is unreachable.
"""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV = dotenv_values(REPO_ROOT / ".env")
TEST_DATABASE_URL = ENV.get("TEST_DATABASE_URL")
os.environ["DATABASE_URL"] = TEST_DATABASE_URL or "postgresql+psycopg://missing/missing"

PORTAL_TABLES = ("interactions_portal, feedback, explanation_ratings, user_tags, user_interests, chat_messages, "
                 "token_attributions")


def database_reachable() -> bool:
    import psycopg
    try:
        with psycopg.connect(TEST_DATABASE_URL.replace("+psycopg", ""), connect_timeout=3):
            return True
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "tests/backend" in str(item.fspath):
            item.add_marker(pytest.mark.needs_artifacts)   # these tests load the real engine and data
    if TEST_DATABASE_URL and database_reachable():
        return
    skip = pytest.mark.skip(reason="test database not reachable: start it with `docker compose up -d db`")
    for item in items:
        if "tests/backend" in str(item.fspath):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def prepared_database():
    """alembic upgrade head + seed_db.py on the test database, then empty the portal tables.

    Skipped with TEST_DATABASE_READY=1: several pytest processes can then share a database that one
    earlier run prepared, without truncating each other's rows.
    """
    if os.environ.get("TEST_DATABASE_READY") == "1":
        return
    environment = os.environ | {"ALEMBIC_DATABASE_URL": TEST_DATABASE_URL}
    python = sys.executable
    subprocess.run([python, "-m", "alembic", "-c", "backend/alembic.ini", "upgrade", "head"],
                   cwd=REPO_ROOT, env=environment, check=True, capture_output=True)
    subprocess.run([python, "pipeline/seed_db.py", "--database-url", TEST_DATABASE_URL],
                   cwd=REPO_ROOT, env=environment, check=True, capture_output=True)
    from sqlalchemy import text

    from backend.app.db.session import engine
    with engine.begin() as connection:
        connection.execute(text(f"TRUNCATE {PORTAL_TABLES}"))
        connection.execute(text("DELETE FROM users WHERE dataset_user_id IS NULL AND role <> 'admin'"))


@pytest.fixture(scope="session")
def client(prepared_database):
    """One app (and one engine load) for the whole session."""
    from fastapi.testclient import TestClient

    from backend.app.main import app
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def fresh_rate_limits():
    """Each test starts with empty rate-limit counters (the limiter keeps them in memory)."""
    from backend.app.core.limiter import limiter
    limiter.reset()
    yield


def login(client, email: str, password: str) -> dict:
    response = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return response.json()


def auth(tokens: dict) -> dict:
    return {"Authorization": f"Bearer {tokens['access_token']}"}


@pytest.fixture
def demo_headers(client):
    """Headers for a demo account: demo_headers(503)."""
    def make(dataset_user_id: int) -> dict:
        return auth(login(client, f"demo{dataset_user_id}@researchhub.local", ENV["DEMO_PASSWORD"]))
    return make


@pytest.fixture
def admin_headers(client) -> dict:
    return auth(login(client, ENV["ADMIN_EMAIL"], ENV["ADMIN_PASSWORD"]))


@pytest.fixture
def new_user(client):
    """A brand-new portal account: (headers, tokens, email)."""
    email = f"test-{uuid.uuid4().hex[:10]}@example.org"
    response = client.post("/api/v1/auth/register",
                           json={"email": email, "password": "a-long-password", "name": "Test researcher"})
    assert response.status_code == 201, response.text
    tokens = response.json()
    return auth(tokens), tokens, email
