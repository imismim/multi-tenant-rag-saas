import hashlib
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import EMBEDDING_DIMENSION
from app.domain.entities import Document, NewChunk, Workspace
from app.repositories.chunks import ChunkRepository
from app.repositories.documents import DocumentRepository
from app.repositories.workspaces import WorkspaceRepository

pytestmark = pytest.mark.db


@pytest.fixture
def chunks(session: AsyncSession) -> ChunkRepository:
    return ChunkRepository(session)


@pytest.fixture
async def workspace(session: AsyncSession) -> Workspace:
    return await WorkspaceRepository(session).add(name="Research")


@pytest.fixture
async def other(session: AsyncSession) -> Workspace:
    return await WorkspaceRepository(session).add(name="Other")


async def add_document(session: AsyncSession, workspace_id: uuid.UUID, content: bytes) -> Document:
    return await DocumentRepository(session).add(
        workspace_id,
        document_id=uuid.uuid4(),
        filename="notes.pdf",
        content_type="application/pdf",
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        uploaded_by=None,
    )


@pytest.fixture
async def document(session: AsyncSession, workspace: Workspace) -> Document:
    return await add_document(session, workspace.id, b"one")


def new_chunk(ordinal: int, text: str = "", page: int | None = 1) -> NewChunk:
    return NewChunk(
        ordinal=ordinal,
        page=page,
        text=text or f"Chunk number {ordinal}.",
        embedding=[ordinal / 10] * EMBEDDING_DIMENSION,
    )


async def stored(chunks: ChunkRepository, document: Document) -> list[tuple[int, int | None, str]]:
    return [
        (c.ordinal, c.page, c.text)
        for c in await chunks.list_for_document(document.workspace_id, document.id)
    ]


async def test_replace_stores_the_chunks_in_order(
    chunks: ChunkRepository, document: Document
) -> None:
    await chunks.replace(
        document.workspace_id,
        document.id,
        [new_chunk(1, "Second", page=2), new_chunk(0, "First", page=None)],
    )

    listed = await chunks.list_for_document(document.workspace_id, document.id)
    assert [(c.ordinal, c.page, c.text) for c in listed] == [(0, None, "First"), (1, 2, "Second")]
    assert {(c.workspace_id, c.document_id) for c in listed} == {
        (document.workspace_id, document.id)
    }
    assert all(c.created_at.tzinfo is not None for c in listed)


async def test_embeddings_are_stored_exactly(
    session: AsyncSession, chunks: ChunkRepository, document: Document
) -> None:
    embedding = [0.25, -1.5] + [0.0] * (EMBEDDING_DIMENSION - 2)
    await chunks.replace(
        document.workspace_id,
        document.id,
        [NewChunk(ordinal=0, page=None, text="t", embedding=embedding)],
    )

    raw = await session.scalar(
        text("SELECT embedding::text FROM chunks WHERE document_id = :id"), {"id": document.id}
    )
    assert raw is not None
    assert [float(x) for x in raw.strip("[]").split(",")] == embedding


async def test_replacing_again_replaces_and_never_duplicates(
    chunks: ChunkRepository, document: Document
) -> None:
    await chunks.replace(document.workspace_id, document.id, [new_chunk(i) for i in range(3)])

    await chunks.replace(document.workspace_id, document.id, [new_chunk(0, "Only one")])
    await chunks.replace(document.workspace_id, document.id, [new_chunk(0, "Only one")])

    assert await stored(chunks, document) == [(0, 1, "Only one")]


async def test_a_failed_replace_keeps_the_previous_chunks(
    session: AsyncSession, chunks: ChunkRepository, document: Document
) -> None:
    await chunks.replace(document.workspace_id, document.id, [new_chunk(0, "Kept")])

    invalid = NewChunk(ordinal=1, page=0, text="page 0 breaks a check", embedding=[0.0] * 1024)
    with pytest.raises(IntegrityError):
        await chunks.replace(document.workspace_id, document.id, [new_chunk(0, "New"), invalid])

    # The delete and the insert ran in one savepoint: both rolled back, the session is usable.
    assert await stored(chunks, document) == [(0, 1, "Kept")]


async def test_replace_leaves_other_documents_alone(
    session: AsyncSession, chunks: ChunkRepository, document: Document
) -> None:
    neighbour = await add_document(session, document.workspace_id, b"two")
    await chunks.replace(neighbour.workspace_id, neighbour.id, [new_chunk(0, "Neighbour")])

    await chunks.replace(document.workspace_id, document.id, [new_chunk(0, "Mine")])

    assert await stored(chunks, neighbour) == [(0, 1, "Neighbour")]


async def test_reads_and_deletes_are_scoped_to_the_workspace(
    chunks: ChunkRepository, document: Document, other: Workspace
) -> None:
    await chunks.replace(document.workspace_id, document.id, [new_chunk(0)])

    assert await chunks.list_for_document(other.id, document.id) == []
    assert await chunks.delete_for_document(other.id, document.id) == 0
    assert len(await stored(chunks, document)) == 1

    assert await chunks.delete_for_document(document.workspace_id, document.id) == 1
    assert await stored(chunks, document) == []


async def test_a_chunk_cannot_point_at_another_workspaces_document(
    chunks: ChunkRepository, document: Document, other: Workspace
) -> None:
    with pytest.raises(IntegrityError, match="fk_chunks_workspace_id_document_id_documents"):
        await chunks.replace(other.id, document.id, [new_chunk(0)])


@pytest.mark.parametrize(
    ("ordinal", "page", "chunk_text"),
    [(-1, 1, "ok"), (0, 0, "ok"), (0, 1, "")],
)
async def test_checks_reject_invalid_chunks(
    chunks: ChunkRepository,
    document: Document,
    ordinal: int,
    page: int | None,
    chunk_text: str,
) -> None:
    invalid = NewChunk(
        ordinal=ordinal, page=page, text=chunk_text, embedding=[0.0] * EMBEDDING_DIMENSION
    )

    with pytest.raises(IntegrityError, match="ck_chunks_"):
        await chunks.replace(document.workspace_id, document.id, [invalid])


async def test_deleting_the_document_deletes_its_chunks(
    session: AsyncSession, chunks: ChunkRepository, document: Document
) -> None:
    await chunks.replace(document.workspace_id, document.id, [new_chunk(0)])

    await DocumentRepository(session).delete(document.workspace_id, document.id)

    assert await stored(chunks, document) == []


async def test_deleting_the_workspace_deletes_its_chunks(
    session: AsyncSession, chunks: ChunkRepository, document: Document
) -> None:
    await chunks.replace(document.workspace_id, document.id, [new_chunk(0)])

    await WorkspaceRepository(session).delete(document.workspace_id)

    assert await stored(chunks, document) == []


async def test_full_text_column_is_generated_with_the_simple_configuration(
    session: AsyncSession, chunks: ChunkRepository, document: Document
) -> None:
    await chunks.replace(
        document.workspace_id, document.id, [new_chunk(0, "Звіт про Київ and the reports")]
    )

    def matches(query: str) -> object:
        return session.scalar(
            text("SELECT tsv @@ plainto_tsquery('simple', :q) FROM chunks WHERE document_id = :id"),
            {"q": query, "id": document.id},
        )

    # `simple` lowercases but does not stem, so it works for any language.
    assert await matches("київ") is True
    assert await matches("звіт") is True
    assert await matches("reports") is True
    assert await matches("report") is False


async def test_the_migration_creates_the_vector_column_and_search_indexes(
    session: AsyncSession,
) -> None:
    dimension = await session.scalar(
        text(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
        )
    )
    rows = await session.execute(
        text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'")
    )
    indexes = {name: definition for name, definition in rows}

    assert dimension == EMBEDDING_DIMENSION
    assert "USING hnsw (embedding vector_cosine_ops)" in indexes["ix_chunks_embedding_hnsw"]
    assert "USING gin (tsv)" in indexes["ix_chunks_tsv"]
    assert "(workspace_id, document_id)" in indexes["ix_chunks_workspace_id_document_id"]
    assert "UNIQUE" in indexes["uq_chunks_document_id_ordinal"]
