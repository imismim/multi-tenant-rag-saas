import pytest

from app.core.config import Settings


@pytest.fixture(scope="session")
def docker_settings() -> Settings:
    """Settings from the environment / `.env`, for tests marked `db` only.

    Unit tests build their own `Settings(...)` and never need this.
    """
    return Settings()
