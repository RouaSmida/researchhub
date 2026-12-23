"""Settings read from the repository's .env (never hard-coded). See .env.example for every key."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed configuration; secrets are SecretStr so they never show up in logs or reprs."""

    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    database_url: str
    jwt_secret: SecretStr
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 15
    refresh_token_days: int = 7
    cors_origins: str = "http://localhost:5173"   # comma-separated list

    rate_limit_default: str = "60/minute"
    rate_limit_sensitive: str = "10/minute"        # /auth/login and /chat
    rate_limit_enabled: bool = True

    # Database connections. Every uvicorn worker is a process with its own pool, so the API can open up to
    # api_workers x (db_pool_size + db_max_overflow) connections; the startup check in db/session.py
    # refuses a setting that does not fit in PostgreSQL's max_connections minus db_reserved_connections.
    api_workers: int = Field(default=1, ge=1, description="uvicorn --workers (start.sh passes API_WORKERS)")
    db_pool_size: int = 10
    db_max_overflow: int = 5
    db_pool_timeout_seconds: int = 30
    db_reserved_connections: int = 20     # left for migrations, seeding, psql, the tests and a dev server

    # Engine: which papers the API may recommend. The frozen cold papers are recommendable in the
    # portal (content methods score them); evaluation keeps its own masks offline.
    load_engine: bool = Field(default=True, description="False only in tests that do not need recommendations")

    # Assistant (engine/agent.py). Provider: gemini | groq | ollama | none (none = extractive mode).
    # gemini-3.5-flash-lite: a Flash-Lite model this key can call on the free tier (2-5 s per call;
    # gemini-3.8-flash also works but took ~30 s per call when tested). Keys never leave the server.
    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_base_url: str = ""                       # groq / ollama only
    llm_requests_per_minute: int = Field(default=10, ge=1, description="client-side pacing, below the free-tier RPM")
    gemini_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    assistant_dense_retrieval: bool = Field(default=True, description="load the SPECTER2 query encoder lazily")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
