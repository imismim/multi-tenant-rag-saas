from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings. The only place that reads environment variables.

    Values come from the environment or `.env`; see `.env.example`.
    Connection settings have no defaults so a missing value fails at startup.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "multi-tenant-rag-saas"
    app_env: Literal["local", "test", "production"] = "local"
    log_level: str = "INFO"
    database_url: str


@lru_cache
def get_settings() -> Settings:
    return Settings()
