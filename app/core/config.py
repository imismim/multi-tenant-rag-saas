from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

JWT_SECRET_MIN_LENGTH = 32


class Settings(BaseSettings):
    """Application settings. The only place that reads environment variables.

    Values come from the environment or `.env`; see `.env.example`.
    Connection settings and secrets have no defaults so a missing value fails at startup.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "multi-tenant-rag-saas"
    app_env: Literal["local", "test", "production"] = "local"
    log_level: str = "INFO"
    database_url: str
    redis_url: str
    # Dedicated database for tests marked `db`; each test runs in a rolled-back transaction.
    test_database_url: str | None = None

    # Auth
    jwt_secret: SecretStr = Field(min_length=JWT_SECRET_MIN_LENGTH)
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    access_token_ttl_minutes: int = Field(default=30, gt=0)
    refresh_token_ttl_days: int = Field(default=30, gt=0)
    password_min_length: int = Field(default=12, gt=0)

    # Documents
    # Uploaded files live under `<storage_root>/<workspace_id>/<document_id>`.
    # A relative path resolves from the working directory.
    storage_root: Path = Path("var/storage")
    # Size of the file itself, not of the multipart request body.
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
