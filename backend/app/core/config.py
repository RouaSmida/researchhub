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

    # Engine: which papers the API may recommend. The frozen cold papers are recommendable in the
    # portal (content methods score them); evaluation keeps its own masks offline.
    load_engine: bool = Field(default=True, description="False only in tests that do not need recommendations")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
