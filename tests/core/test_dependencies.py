"""App wiring that needs no running services."""

from collections.abc import AsyncGenerator, Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.gemini_llm_client import GeminiLLMClient
from app.adapters.voyage_embedder import VoyageEmbedder
from app.adapters.voyage_reranker import VoyageReranker
from app.core.config import Settings
from app.core.dependencies import (
    AppResources,
    build_resources,
    get_session,
    get_transaction_hooks,
)


class Recorder:
    def __init__(self) -> None:
        self.events: list[str] = []

    def hook(self, name: str) -> Callable[[], Awaitable[None]]:
        async def run() -> None:
            self.events.append(name)

        return run


@pytest.fixture
def resources() -> AppResources:
    # An unbound session: commit and rollback with no pending work need no connection.
    return cast(AppResources, SimpleNamespace(session_factory=async_sessionmaker()))


async def start(resources: AppResources) -> tuple[AsyncGenerator[AsyncSession], AsyncSession]:
    generator = get_session(resources)
    return generator, await anext(generator)


async def test_after_commit_hooks_run_once_the_transaction_is_committed(
    resources: AppResources,
) -> None:
    recorder = Recorder()
    generator, session = await start(resources)
    hooks = get_transaction_hooks(session)
    hooks.after_commit(recorder.hook("commit 1"))
    hooks.after_commit(recorder.hook("commit 2"))
    hooks.after_rollback(recorder.hook("rollback"))

    with pytest.raises(StopAsyncIteration):
        await anext(generator)

    assert recorder.events == ["commit 1", "commit 2"]


async def test_after_rollback_hooks_run_when_the_request_fails(resources: AppResources) -> None:
    recorder = Recorder()
    generator, session = await start(resources)
    hooks = get_transaction_hooks(session)
    hooks.after_commit(recorder.hook("commit"))
    hooks.after_rollback(recorder.hook("rollback"))

    with pytest.raises(ValueError, match="endpoint failed"):
        await generator.athrow(ValueError("endpoint failed"))

    assert recorder.events == ["rollback"]


async def test_after_rollback_hooks_run_when_the_commit_fails(
    resources: AppResources, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = Recorder()
    generator, session = await start(resources)
    hooks = get_transaction_hooks(session)
    hooks.after_commit(recorder.hook("commit"))
    hooks.after_rollback(recorder.hook("rollback"))

    async def failing_commit() -> None:
        raise ConnectionError("lost the database")

    monkeypatch.setattr(session, "commit", failing_commit)

    with pytest.raises(ConnectionError):
        await anext(generator)

    assert recorder.events == ["rollback"]


async def test_after_rollback_hooks_run_even_if_the_rollback_fails(
    resources: AppResources, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped connection can break the rollback too; stored files must still be removed."""
    recorder = Recorder()
    generator, session = await start(resources)
    get_transaction_hooks(session).after_rollback(recorder.hook("rollback"))

    async def lost_connection() -> None:
        raise ConnectionError("lost the database")

    monkeypatch.setattr(session, "commit", lost_connection)
    monkeypatch.setattr(session, "rollback", lost_connection)

    with pytest.raises(ConnectionError):
        await anext(generator)

    assert recorder.events == ["rollback"]


async def test_each_session_has_its_own_hooks(resources: AppResources) -> None:
    _, first = await start(resources)
    _, second = await start(resources)

    assert get_transaction_hooks(first) is get_transaction_hooks(first)
    assert get_transaction_hooks(first) is not get_transaction_hooks(second)


async def test_start_creates_the_storage_root(tmp_path: Path) -> None:
    root = tmp_path / "var" / "storage"
    settings = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://unused@localhost/unused",
        redis_url="redis://localhost:6379/0",
        jwt_secret="x" * 32,
        celery_broker_url="memory://",
        storage_root=root,
    )
    resources = build_resources(settings)  # engine and Redis connect lazily

    await resources.start()

    assert root.is_dir()
    await resources.aclose()


def offline_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "database_url": "postgresql+asyncpg://unused@localhost/unused",
        "redis_url": "redis://localhost:6379/0",
        "jwt_secret": "x" * 32,
        "celery_broker_url": "memory://",
        "voyage_api_key": None,
        "gemini_api_key": None,
    }
    return Settings(_env_file=None, **{**values, **overrides})  # type: ignore[arg-type]


async def test_search_uses_voyage_when_a_key_is_set() -> None:
    resources = build_resources(offline_settings(voyage_api_key="pa-not-real"))

    assert isinstance(resources.embedder, VoyageEmbedder)
    assert isinstance(resources.reranker, VoyageReranker)
    await resources.aclose()
    assert resources.http_client.is_closed


async def test_reranking_can_be_disabled() -> None:
    resources = build_resources(
        offline_settings(voyage_api_key="pa-not-real", rerank_enabled=False)
    )

    assert isinstance(resources.embedder, VoyageEmbedder)
    assert resources.reranker is None
    await resources.aclose()


async def test_without_a_key_search_is_off_and_says_so_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    resources = build_resources(offline_settings())

    assert (resources.embedder, resources.reranker) == (None, None)
    [warning] = [r for r in caplog.records if r.getMessage() == "search disabled"]
    assert vars(warning)["reason"] == "VOYAGE_API_KEY is not set"
    await resources.aclose()


async def test_chat_uses_gemini_when_a_key_is_set() -> None:
    resources = build_resources(offline_settings(gemini_api_key="not-real"))

    assert isinstance(resources.llm, GeminiLLMClient)
    await resources.aclose()


async def test_without_a_gemini_key_chat_is_off_and_says_so_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    resources = build_resources(offline_settings(voyage_api_key="pa-not-real"))

    assert resources.llm is None
    assert resources.embedder is not None  # search is unaffected
    [warning] = [r for r in caplog.records if r.getMessage() == "chat disabled"]
    assert vars(warning)["reason"] == "GEMINI_API_KEY is not set"
    await resources.aclose()
