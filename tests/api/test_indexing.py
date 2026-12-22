"""End to end on the test database: upload through the API, then run the indexing service
the way the worker does (real repositories and transactions; fake storage and embedder)."""

import uuid
from functools import partial

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.worker import indexing_transaction
from app.db.models import EMBEDDING_DIMENSION
from app.repositories.chunks import ChunkRepository
from app.services.indexing import IndexingService
from tests.api.conftest import Caller, MakeUser
from tests.api.helpers import upload
from tests.fakes import FakeEmbedder, FakeFileStorage
from tests.pdf_builder import make_pdf

pytestmark = pytest.mark.db

PAGE = "Indexing test sentence number {i}. "
PDF = make_pdf([PAGE.format(i=1) * 20, "", PAGE.format(i=3) * 3])  # pages 1 and 3 have text


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder(dimension=EMBEDDING_DIMENSION)


@pytest.fixture
def indexing(
    session_factory: async_sessionmaker[AsyncSession],
    file_storage: FakeFileStorage,
    embedder: FakeEmbedder,
) -> IndexingService:
    return IndexingService(
        transaction=partial(indexing_transaction, session_factory),
        storage=file_storage,
        embedder=embedder,
        chunk_size=300,
        chunk_overlap=50,
        max_chunks=100,
    )


@pytest.fixture
async def alice(make_user: MakeUser) -> Caller:
    return await make_user("Alice")


async def new_workspace(client: AsyncClient, caller: Caller, name: str) -> uuid.UUID:
    response = await client.post("/workspaces", json={"name": name}, headers=caller.headers)
    return uuid.UUID(response.json()["id"])


async def uploaded(
    client: AsyncClient, caller: Caller, workspace_id: uuid.UUID, filename: str, content: bytes
) -> uuid.UUID:
    response = await upload(client, str(workspace_id), caller.headers, filename, content)
    assert response.status_code == 202, response.text
    return uuid.UUID(response.json()["id"])


async def document_body(
    client: AsyncClient, caller: Caller, workspace_id: uuid.UUID, document_id: uuid.UUID
) -> dict[str, object]:
    path = f"/workspaces/{workspace_id}/documents/{document_id}"
    body: dict[str, object] = (await client.get(path, headers=caller.headers)).json()
    return body


async def chunk_rows(
    session_factory: async_sessionmaker[AsyncSession],
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
) -> list[tuple[int, int | None]]:
    async with session_factory() as session:
        chunks = await ChunkRepository(session).list_for_document(workspace_id, document_id)
    return [(chunk.ordinal, chunk.page) for chunk in chunks]


async def test_an_uploaded_pdf_ends_ready_with_chunks_per_page(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    indexing: IndexingService,
    alice: Caller,
) -> None:
    workspace_id = await new_workspace(client, alice, "Research")
    document_id = await uploaded(client, alice, workspace_id, "report.pdf", PDF)

    await indexing.index(workspace_id, document_id)

    body = await document_body(client, alice, workspace_id, document_id)
    rows = await chunk_rows(session_factory, workspace_id, document_id)
    assert (body["status"], body["error_message"]) == ("ready", None)
    assert body["chunk_count"] == len(rows) > 2
    assert body["indexed_at"] is not None
    assert [ordinal for ordinal, _ in rows] == list(range(len(rows)))
    assert {page for _, page in rows} == {1, 3}


async def test_indexing_again_does_not_duplicate_chunks(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    indexing: IndexingService,
    alice: Caller,
) -> None:
    workspace_id = await new_workspace(client, alice, "Research")
    document_id = await uploaded(client, alice, workspace_id, "report.pdf", PDF)
    await indexing.index(workspace_id, document_id)
    first = await chunk_rows(session_factory, workspace_id, document_id)

    await indexing.index(workspace_id, document_id)

    assert await chunk_rows(session_factory, workspace_id, document_id) == first
    body = await document_body(client, alice, workspace_id, document_id)
    assert body["chunk_count"] == len(first)


async def test_a_broken_file_ends_failed_with_a_message_and_no_chunks(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    indexing: IndexingService,
    embedder: FakeEmbedder,
    alice: Caller,
) -> None:
    workspace_id = await new_workspace(client, alice, "Research")
    document_id = await uploaded(client, alice, workspace_id, "broken.pdf", b"%PDF-1.7 broken")

    await indexing.index(workspace_id, document_id)

    body = await document_body(client, alice, workspace_id, document_id)
    assert (body["status"], body["error_message"]) == (
        "failed",
        "The file could not be read as a PDF.",
    )
    assert (body["chunk_count"], body["indexed_at"]) == (None, None)
    assert await chunk_rows(session_factory, workspace_id, document_id) == []
    assert embedder.calls == []


async def test_a_reindexed_ready_document_keeps_its_chunks_until_the_new_run(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    indexing: IndexingService,
    alice: Caller,
) -> None:
    workspace_id = await new_workspace(client, alice, "Research")
    document_id = await uploaded(client, alice, workspace_id, "report.pdf", PDF)
    await indexing.index(workspace_id, document_id)
    before = await chunk_rows(session_factory, workspace_id, document_id)

    path = f"/workspaces/{workspace_id}/documents/{document_id}/reindex"
    assert (await client.post(path, headers=alice.headers)).json()["status"] == "pending"
    assert await chunk_rows(session_factory, workspace_id, document_id) == before

    await indexing.index(workspace_id, document_id)
    body = await document_body(client, alice, workspace_id, document_id)
    assert (body["status"], body["chunk_count"]) == ("ready", len(before))


async def test_a_task_with_one_workspaces_id_and_anothers_document_does_nothing(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    indexing: IndexingService,
    embedder: FakeEmbedder,
    make_user: MakeUser,
    alice: Caller,
) -> None:
    bob = await make_user("Bob")
    workspace_a = await new_workspace(client, alice, "A")
    workspace_b = await new_workspace(client, bob, "B")
    document_b = await uploaded(client, bob, workspace_b, "b.pdf", PDF)

    await indexing.index(workspace_a, document_b)

    body = await document_body(client, bob, workspace_b, document_b)
    assert body["status"] == "pending"
    assert embedder.calls == []
    assert await chunk_rows(session_factory, workspace_a, document_b) == []
    assert await chunk_rows(session_factory, workspace_b, document_b) == []
