from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.db.models import EMBEDDING_DIMENSION, ChunkModel

VALID: dict[str, Any] = {
    "database_url": "postgresql+asyncpg://unused@localhost/unused",
    "redis_url": "redis://localhost:6379/0",
    "jwt_secret": "x" * 32,
    "celery_broker_url": "memory://",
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


@pytest.mark.parametrize("missing", ["jwt_secret", "redis_url", "celery_broker_url"])
def test_required_auth_settings_have_no_default(
    missing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(missing.upper(), raising=False)
    values = {k: v for k, v in VALID.items() if k != missing}

    with pytest.raises(ValidationError, match=missing):
        Settings(_env_file=None, **values)


def test_indexing_defaults_match_the_spec() -> None:
    settings = make_settings()

    assert settings.voyage_api_key is None
    assert settings.voyage_base_url == "https://ai.mongodb.com/v1"
    assert settings.embedding_model == "voyage-4"
    assert settings.embedding_dimension == 1024
    assert settings.embedding_batch_size == 128
    assert settings.embedding_timeout_seconds == 30
    assert settings.chunk_size_chars == 1200
    assert settings.chunk_overlap_chars == 200
    assert settings.max_chunks_per_document == 2000
    assert settings.indexing_max_attempts == 5
    assert settings.indexing_retry_backoff_max_seconds == 600
    assert settings.indexing_time_limit_seconds == 900


@pytest.mark.parametrize("overlap", [1200, 1500])
def test_chunk_overlap_must_be_smaller_than_the_chunk_size(overlap: int) -> None:
    with pytest.raises(ValidationError, match="chunk_overlap_chars"):
        make_settings(chunk_size_chars=1200, chunk_overlap_chars=overlap)


def test_chunk_overlap_of_zero_is_allowed() -> None:
    assert make_settings(chunk_overlap_chars=0).chunk_overlap_chars == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_dimension", 0),
        ("embedding_batch_size", 0),
        # Voyage accepts at most 1000 texts per request.
        ("embedding_batch_size", 1001),
        ("embedding_timeout_seconds", 0),
        ("chunk_size_chars", 0),
        ("chunk_overlap_chars", -1),
        ("max_chunks_per_document", 0),
        ("indexing_max_attempts", 0),
        ("indexing_retry_backoff_max_seconds", 0),
        ("indexing_time_limit_seconds", 0),
    ],
)
def test_indexing_settings_out_of_range_are_rejected(field: str, value: int) -> None:
    with pytest.raises(ValidationError, match=field):
        make_settings(**{field: value})


def test_voyage_api_key_is_not_exposed_in_repr() -> None:
    settings = make_settings(voyage_api_key="voyage-secret-key")

    assert "voyage-secret-key" not in repr(settings)
    assert settings.voyage_api_key is not None
    assert settings.voyage_api_key.get_secret_value() == "voyage-secret-key"


def test_embedding_dimension_default_matches_the_chunks_vector_column() -> None:
    """Changing either one alone breaks inserts: a new dimension needs a migration."""
    column_dimension = ChunkModel.__table__.c.embedding.type.dim

    assert make_settings().embedding_dimension == column_dimension == EMBEDDING_DIMENSION
