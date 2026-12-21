from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.core.config import Settings

VALID: dict[str, Any] = {
    "database_url": "postgresql+asyncpg://unused@localhost/unused",
    "redis_url": "redis://localhost:6379/0",
    "jwt_secret": "x" * 32,
}


def make_settings(**overrides: Any) -> Settings:
    # _env_file=None: the test must not depend on a local .env.
    return Settings(_env_file=None, **{**VALID, **overrides})


def test_auth_defaults_match_the_spec() -> None:
    settings = make_settings()

    assert settings.jwt_algorithm == "HS256"
    assert settings.access_token_ttl_minutes == 30
    assert settings.refresh_token_ttl_days == 30
    assert settings.password_min_length == 12


def test_upload_defaults_match_the_spec() -> None:
    settings = make_settings()

    assert settings.storage_root == Path("var/storage")
    assert settings.max_upload_bytes == 20 * 1024 * 1024


@pytest.mark.parametrize("value", [0, -1])
def test_max_upload_bytes_must_be_positive(value: int) -> None:
    with pytest.raises(ValidationError, match="max_upload_bytes"):
        make_settings(max_upload_bytes=value)


def test_jwt_secret_is_not_exposed_in_repr() -> None:
    settings = make_settings(jwt_secret="s" * 40)

    assert "s" * 40 not in repr(settings)
    assert settings.jwt_secret.get_secret_value() == "s" * 40


def test_jwt_secret_shorter_than_32_characters_is_rejected() -> None:
    with pytest.raises(ValidationError, match="jwt_secret"):
        make_settings(jwt_secret="x" * 31)


@pytest.mark.parametrize("missing", ["jwt_secret", "redis_url"])
def test_required_auth_settings_have_no_default(
    missing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(missing.upper(), raising=False)
    values = {k: v for k, v in VALID.items() if k != missing}

    with pytest.raises(ValidationError, match=missing):
        Settings(_env_file=None, **values)
