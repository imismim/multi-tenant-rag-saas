import hashlib
import uuid
from dataclasses import replace

import pytest
from fastapi import FastAPI
from httpx import AsyncClient, Response
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.dependencies import AppResources
from app.db.models import EMBEDDING_DIMENSION
from app.domain.entities import NewChunk, WorkspaceRole
from app.domain.errors import TemporaryFailureError
from app.repositories.chunks import ChunkRepository
from app.repositories.documents import DocumentRepository
from tests.api.conftest import AddMember, Caller, MakeUser
from tests.api.helpers import assert_error
from tests.fakes import FakeEmbedder, FakeReranker

pytestmark = pytest.mark.db


def vector(axis: int) -> list[float]:
    values = [0.0] * EMBEDDING_DIMENSION
    values[axis] = 1.0
    return values


async def add_indexed_document(
    session_factory: async_sessionmaker[AsyncSession],
    workspace_id: str,
    filename: str,
    texts: list[tuple[str, list[float]]],
) -> uuid.UUID:
    """A ready document with chunks on pages 1, 2, ... (test setup, bypasses indexing)."""
    async with session_factory() as session:
        document = await DocumentRepository(session).add(
            uuid.UUID(workspace_id),
            document_id=uuid.uuid4(),
            filename=filename,
            content_type="application/pdf",
            size_bytes=1,
            sha256=hashlib.sha256(filename.encode() + workspace_id.encode()).hexdigest(),
            uploaded_by=None,
        )
        await ChunkRepository(session).replace(
            document.workspace_id,
            document.id,
            [
                NewChunk(ordinal=i, page=i + 1, text=text, embedding=embedding)
                for i, (text, embedding) in enumerate(texts)
            ],
        )
        await session.commit()
    return document.id


@pytest.fixture
async def owner(make_user: MakeUser) -> Caller:
    return await make_user("Olena")


@pytest.fixture
async def workspace(client: AsyncClient, owner: Caller) -> str:
    response = await client.post("/workspaces", json={"name": "Research"}, headers=owner.headers)
    return str(response.json()["id"])


async def search(
    client: AsyncClient, workspace_id: str, caller: Caller, body: dict[str, object]
) -> Response:
    return await client.post(
        f"/workspaces/{workspace_id}/search", json=body, headers=caller.headers
    )


async def test_search_returns_ranked_chunks_with_scores_and_sources(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    owner: Caller,
    workspace: str,
    embedder: FakeEmbedder,
    reranker: FakeReranker,
) -> None:
    embedder.query_vector = vector(0)
    document_id = await add_indexed_document(
        session_factory,
        workspace,
        "report.pdf",
        # Unambiguous ranks. Vector: 1st, 2nd, 3rd (orthogonal). Text: the first chunk
        # says "fusion" twice, so it outranks the third; the second does not match.
        [
            ("Fusion merges rankings; fusion needs both retrievers.", vector(0)),
            ("Unrelated text about cooking.", [*vector(0)[:1], 1.0, *vector(0)[2:]]),
            ("Reciprocal rank fusion uses ranks, not scores.", vector(2)),
        ],
    )
    reranker.scores = {"Reciprocal rank fusion uses ranks, not scores.": 0.9}

    response = await search(client, workspace, owner, {"query": "  fusion  ", "top_k": 2})

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["query"], body["reranked"]) == ("fusion", True)
    first, second = body["results"]
    assert (first["rank"], first["text"], first["page"]) == (
        1,
        "Reciprocal rank fusion uses ranks, not scores.",
        3,
    )
    assert (first["score"], first["rerank_score"]) == (0.9, 0.9)
    assert first["rrf_score"] == pytest.approx(1 / 62 + 1 / 63)  # text rank 2, vector rank 3
    assert (first["document_id"], first["filename"], first["ordinal"]) == (
        str(document_id),
        "report.pdf",
        2,
    )
    uuid.UUID(first["chunk_id"])
    assert (second["rank"], second["text"]) == (
        2,
        "Fusion merges rankings; fusion needs both retrievers.",
    )
    assert set(first) == {
        "rank", "score", "rrf_score", "rerank_score", "document_id", "filename", "page",
        "chunk_id", "ordinal", "text",
    }  # fmt: skip


async def test_top_k_defaults_to_the_configured_value(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    owner: Caller,
    workspace: str,
) -> None:
    await add_indexed_document(
        session_factory, workspace, "many.pdf", [(f"chunk {i}", vector(i)) for i in range(10)]
    )

    response = await search(client, workspace, owner, {"query": "chunk"})

    assert len(response.json()["results"]) == 8


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 2001},
        {"query": "fusion", "top_k": 0},
        {"query": "fusion", "top_k": 51},
        {"top_k": 3},
        {"query": 42},
    ],
)
async def test_invalid_requests_are_422(
    client: AsyncClient, owner: Caller, workspace: str, body: dict[str, object]
) -> None:
    assert_error(await search(client, workspace, owner, body), 422, "validation_error")


async def test_an_empty_workspace_has_no_results(
    client: AsyncClient, owner: Caller, workspace: str, reranker: FakeReranker
) -> None:
    response = await search(client, workspace, owner, {"query": "anything"})

    assert response.status_code == 200
    assert response.json() == {"query": "anything", "reranked": False, "results": []}
    assert reranker.calls == []


async def test_a_plain_member_may_search(
    client: AsyncClient,
    make_user: MakeUser,
    add_member: AddMember,
    workspace: str,
) -> None:
    member = await make_user("Taras")
    await add_member(uuid.UUID(workspace), member, WorkspaceRole.MEMBER)

    assert (await search(client, workspace, member, {"query": "fusion"})).status_code == 200


async def test_an_embedding_outage_is_503_without_details(
    client: AsyncClient, owner: Caller, workspace: str, embedder: FakeEmbedder
) -> None:
    embedder.fail_with = TemporaryFailureError("The embedding service is unavailable.")

    response = await search(client, workspace, owner, {"query": "fusion"})

    assert_error(response, 503, "search_unavailable")
    assert response.json()["error"]["message"] == "Search is temporarily unavailable."


async def test_without_reranking_the_fused_score_is_the_score(
    app: FastAPI,
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    owner: Caller,
    workspace: str,
) -> None:
    resources: AppResources = app.state.resources
    app.state.resources = replace(resources, reranker=None)
    await add_indexed_document(session_factory, workspace, "a.pdf", [("fusion", vector(0))])

    body = (await search(client, workspace, owner, {"query": "fusion"})).json()

    assert body["reranked"] is False
    [result] = body["results"]
    assert result["rerank_score"] is None
    assert result["score"] == result["rrf_score"] == pytest.approx(2 / 61)


async def test_without_an_embedder_search_is_503_but_non_members_still_get_404(
    app: FastAPI, client: AsyncClient, make_user: MakeUser, owner: Caller, workspace: str
) -> None:
    resources: AppResources = app.state.resources
    app.state.resources = replace(resources, embedder=None, reranker=None)
    stranger = await make_user("Stranger")

    assert_error(await search(client, workspace, owner, {"query": "q"}), 503, "search_unavailable")
    assert_error(await search(client, workspace, stranger, {"query": "q"}), 404, "not_found")
