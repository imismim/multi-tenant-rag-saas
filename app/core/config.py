from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

JWT_SECRET_MIN_LENGTH = 32
# Voyage accepts at most this many texts in one embeddings request.
VOYAGE_MAX_TEXTS_PER_REQUEST = 1000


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

    # Indexing queue (RabbitMQ through Celery), e.g. `amqp://user:pass@host:5672//`.
    celery_broker_url: str

    # Embeddings (Voyage AI through the Atlas Embedding and Reranking API).
    # Optional for the web app; the worker refuses to start without it.
    voyage_api_key: SecretStr | None = None
    voyage_base_url: str = "https://ai.mongodb.com/v1"
    embedding_model: str = "voyage-4"
    # Must equal the `chunks.embedding` column's `vector(N)`; changing it needs a migration.
    embedding_dimension: int = Field(default=1024, gt=0)
    # Texts per request. 128 chunks of 1200 characters stay far below Voyage's token limit.
    embedding_batch_size: int = Field(default=128, ge=1, le=VOYAGE_MAX_TEXTS_PER_REQUEST)
    embedding_timeout_seconds: float = Field(default=30, gt=0)  # per HTTP request

    # Chunking
    chunk_size_chars: int = Field(default=1200, gt=0)
    chunk_overlap_chars: int = Field(default=200, ge=0)  # smaller than chunk_size_chars
    max_chunks_per_document: int = Field(default=2000, gt=0)

    # Indexing task
    indexing_max_attempts: int = Field(default=5, ge=1)  # including the first run
    # Retry n waits a random time up to min(2^n, this) seconds (full jitter).
    indexing_retry_backoff_max_seconds: int = Field(default=600, gt=0)
    # Celery soft time limit per run; the hard limit is 60 seconds more.
    indexing_time_limit_seconds: int = Field(default=900, gt=0)

    # Search (hybrid retrieval)
    search_candidates_per_retriever: int = Field(default=40, ge=1, le=200)
    search_rrf_k: int = Field(default=60, gt=0)  # Reciprocal Rank Fusion constant
    search_default_top_k: int = Field(default=8, gt=0)  # at most search_max_top_k
    search_max_top_k: int = Field(default=50, gt=0)
    search_max_query_chars: int = Field(default=2000, gt=0)
    # `hnsw.ef_search` for vector queries; at least search_candidates_per_retriever.
    search_hnsw_ef_search: int = Field(default=100, gt=0)

    # Reranking (Voyage AI, same key and base URL as embeddings)
    rerank_enabled: bool = True
    rerank_model: str = "rerank-2.5-lite"
    rerank_timeout_seconds: float = Field(default=10, gt=0)  # per HTTP request

    # Chat answers (Google Gemini). The free tier is for development data only: Google may use
    # unpaid prompts and responses to improve its products. Real tenant data needs a billed key.
    gemini_api_key: SecretStr | None = None  # without it chat answers 503
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    chat_model: str = "gemini-helium"
    chat_thinking_level: Literal["minimal", "low", "medium", "high", "xhigh"] = "low"
    chat_max_output_tokens: int = Field(default=2048, gt=0)
    chat_timeout_seconds: float = Field(default=60, gt=0)  # whole request, stream included
    chat_context_chunks: int = Field(default=8, gt=0)  # at most search_max_top_k
    chat_max_context_chars: int = Field(default=24000, gt=0)
    # Below this best rerank score the model is not called (insufficient context).
    chat_min_rerank_score: float = Field(default=0.4, ge=0, le=1)

    @field_validator("voyage_api_key", "gemini_api_key")
    @classmethod
    def _blank_key_is_no_key(cls, key: SecretStr | None) -> SecretStr | None:
        """`.env.example` and docker compose pass an empty string when there is no key."""
        return key if key is not None and key.get_secret_value().strip() else None

    @model_validator(mode="after")
    def _consistent_limits(self) -> Self:
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars")
        if self.search_default_top_k > self.search_max_top_k:
            raise ValueError("search_default_top_k must not exceed search_max_top_k")
        if self.chat_context_chunks > self.search_max_top_k:
            raise ValueError("chat_context_chunks must not exceed search_max_top_k")
        if self.search_hnsw_ef_search < self.search_candidates_per_retriever:
            raise ValueError(
                "search_hnsw_ef_search must be at least search_candidates_per_retriever"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
