import hashlib
import random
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


# --- Retrieval ---


def unit(axis: int, tilt: float = 0.0) -> list[float]:
    """A unit-ish vector along `axis`, tilted towards axis 1 by `tilt` (smaller is closer to e0)."""
    vector = [0.0] * EMBEDDING_DIMENSION
    vector[axis] = 1.0
    vector[1] += tilt
    return vector


QUERY = unit(0)


async def index_texts(
    chunks: ChunkRepository,
    document: Document,
    texts_and_vectors: list[tuple[str, list[float]]],
    page: int | None = 1,
) -> None:
    await chunks.replace(
        document.workspace_id,
        document.id,
        [
            NewChunk(ordinal=i, page=page, text=text, embedding=vector)
            for i, (text, vector) in enumerate(texts_and_vectors)
        ],
    )


async def test_vector_search_ranks_by_cosine_similarity_with_sources(
    chunks: ChunkRepository, document: Document
) -> None:
    await index_texts(
        chunks,
        document,
        [("far", unit(0, tilt=3.0)), ("nearest", unit(0)), ("near", unit(0, tilt=0.5))],
    )

    hits = await chunks.vector_search(document.workspace_id, QUERY, limit=2, ef_search=40)

    assert [h.text for h in hits] == ["nearest", "near"]
    best = hits[0]
    assert (best.document_id, best.filename, best.ordinal, best.page) == (
        document.id,
        "notes.pdf",
        1,
        1,
    )
    assert best.score == pytest.approx(1.0)  # cosine similarity, 1 - distance
    assert hits[1].score < best.score


async def test_vector_search_is_scoped_to_the_workspace(
    session: AsyncSession, chunks: ChunkRepository, document: Document, other: Workspace
) -> None:
    elsewhere = await add_document(session, other.id, b"elsewhere")
    await index_texts(chunks, elsewhere, [("other tenant, perfect match", unit(0))])
    await index_texts(chunks, document, [("mine, weaker match", unit(0, tilt=1.0))])

    hits = await chunks.vector_search(document.workspace_id, QUERY, limit=10, ef_search=40)

    assert [h.text for h in hits] == ["mine, weaker match"]


def random_vector(rng: random.Random, around: list[float] | None = None) -> list[float]:
    """A random direction, or one close to `around`. Random high-dimensional vectors keep the
    HNSW graph connected, unlike hand-made orthogonal or duplicate vectors."""
    noise = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIMENSION)]
    if around is None:
        return noise
    return [a * 40 + n for a, n in zip(around, noise, strict=True)]


async def test_a_small_workspace_gets_its_results_beside_a_large_one(
    session: AsyncSession, chunks: ChunkRepository, document: Document, other: Workspace
) -> None:
    """Without iterative index scans, HNSW returns the `ef_search` nearest rows of every
    tenant and the workspace filter then leaves the small workspace with nothing."""
    rng = random.Random(4)
    big = await add_document(session, other.id, b"big")
    await index_texts(
        chunks, big, [(f"other {i}", random_vector(rng, around=QUERY)) for i in range(300)]
    )
    await index_texts(chunks, document, [(f"mine {i}", random_vector(rng)) for i in range(5)])
    # Force the HNSW plan, the one Postgres picks when a workspace is large. With this little
    # data it would use the workspace B-tree index instead. The DROP is rolled back with the
    # test's transaction.
    await session.execute(text("DROP INDEX ix_chunks_workspace_id_document_id"))
    await session.execute(text("SET LOCAL enable_seqscan = off"))

    hits = await chunks.vector_search(document.workspace_id, QUERY, limit=5, ef_search=10)

    assert sorted(h.text for h in hits) == [f"mine {i}" for i in range(5)]


async def test_text_search_ranks_matches_and_is_scoped_to_the_workspace(
    session: AsyncSession, chunks: ChunkRepository, document: Document, other: Workspace
) -> None:
    v = unit(0)
    await index_texts(
        chunks,
        document,
        [
            ("hybrid search merges vector search with search over words", v),
            ("hybrid models", v),
            ("nothing relevant here", v),
        ],
    )
    elsewhere = await add_document(session, other.id, b"elsewhere")
    await index_texts(chunks, elsewhere, [("hybrid search in another tenant", v)])

    hits = await chunks.text_search(document.workspace_id, "hybrid search", limit=10)

    assert [h.text for h in hits] == ["hybrid search merges vector search with search over words"]
    assert hits[0].score > 0
    assert hits[0].filename == "notes.pdf"


async def test_text_search_handles_ukrainian_and_web_search_syntax(
    chunks: ChunkRepository, document: Document
) -> None:
    v = unit(0)
    await index_texts(
        chunks,
        document,
        [("Київ є столицею України.", v), ("Львів є містом України.", v)],
    )
    workspace_id = document.workspace_id

    assert [h.text for h in await chunks.text_search(workspace_id, "КИЇВ", limit=5)] == [
        "Київ є столицею України."
    ]
    hits = await chunks.text_search(workspace_id, "України -Київ", limit=5)
    assert [h.text for h in hits] == ["Львів є містом України."]
    hits = await chunks.text_search(workspace_id, '"столицею України"', limit=5)
    assert [h.text for h in hits] == ["Київ є столицею України."]


@pytest.mark.parametrize("query", ["?!", "  ", "--"])
async def test_text_search_with_no_searchable_terms_returns_nothing(
    chunks: ChunkRepository, document: Document, query: str
) -> None:
    await index_texts(chunks, document, [("some text", unit(0))])

    assert await chunks.text_search(document.workspace_id, query, limit=5) == []


async def test_text_search_respects_the_limit(chunks: ChunkRepository, document: Document) -> None:
    await index_texts(chunks, document, [(f"apple number {i}", unit(0)) for i in range(5)])

    assert len(await chunks.text_search(document.workspace_id, "apple", limit=3)) == 3
