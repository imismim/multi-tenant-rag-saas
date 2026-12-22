import uuid
from dataclasses import replace

import pytest
from fastapi import FastAPI
from httpx import AsyncClient, Response
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.dependencies import AppResources
from app.domain.entities import WorkspaceRole
from app.domain.errors import TemporaryFailureError
from app.repositories.chunks import ChunkRepository
from tests.api.conftest import AddMember, Caller, MakeUser
from tests.api.helpers import assert_error, sse_events
from tests.api.test_search import add_indexed_document, vector
from tests.fakes import FakeEmbedder, FakeLLMClient, FakeReranker

pytestmark = pytest.mark.db

NOT_FOUND = "I couldn't find the answer in this workspace's documents."


@pytest.fixture
async def owner(make_user: MakeUser) -> Caller:
    return await make_user("Olena")


@pytest.fixture
async def workspace(client: AsyncClient, owner: Caller) -> str:
    response = await client.post("/workspaces", json={"name": "Research"}, headers=owner.headers)
    return str(response.json()["id"])


@pytest.fixture
async def document(
    session_factory: async_sessionmaker[AsyncSession],
    workspace: str,
    embedder: FakeEmbedder,
    reranker: FakeReranker,
) -> uuid.UUID:
    """Two relevant chunks: page 1 ranks first, page 2 second."""
    embedder.query_vector = vector(0)
    reranker.scores = {"Refunds take 14 days.": 0.9, "Shipping is free.": 0.5}
    return await add_indexed_document(
        session_factory,
        workspace,
        "policy.pdf",
        [("Refunds take 14 days.", vector(0)), ("Shipping is free.", vector(1))],
    )


async def chat(
    client: AsyncClient, workspace_id: str, caller: Caller, body: dict[str, object]
) -> Response:
    return await client.post(f"/workspaces/{workspace_id}/chat", json=body, headers=caller.headers)


async def test_an_answer_streams_with_citations_to_real_chunks(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    owner: Caller,
    workspace: str,
    document: uuid.UUID,
    llm: FakeLLMClient,
) -> None:
    llm.deltas = ["Free shipping [2", "],\nrefunds in 14 days [1]."]

    response = await chat(client, workspace, owner, {"question": " How long? "})

    events = sse_events(response)
    assert [name for name, _ in events] == ["sources", "delta", "delta", "done"]
    async with session_factory() as session:
        chunks = await ChunkRepository(session).list_for_document(uuid.UUID(workspace), document)
    citations = [
        {
            "number": number,
            "chunk_id": str(chunk.id),
            "document_id": str(document),
            "filename": "policy.pdf",
            "page": number,
            "ordinal": number - 1,
        }
        for number, chunk in enumerate(chunks, start=1)
    ]
    assert events[0][1] == {
        "sources": [
            {**citation, "text": chunk.text}
            for citation, chunk in zip(citations, chunks, strict=True)
        ]
    }
    assert events[1][1] == {"text": "Free shipping "}
    assert events[2][1] == {"text": "[2],\nrefunds in 14 days [1]."}
    assert events[3][1] == {
        "answer": "Free shipping [2],\nrefunds in 14 days [1].",
        "citations": citations[::-1],
        "insufficient_context": False,
        "truncated": False,
        "reranked": True,
    }
    assert response.headers["cache-control"] == "no-cache"


async def test_an_off_topic_question_gets_the_insufficient_context_answer(
    client: AsyncClient,
    owner: Caller,
    workspace: str,
    document: uuid.UUID,
    reranker: FakeReranker,
    llm: FakeLLMClient,
) -> None:
    reranker.scores = {}  # nothing is relevant

    events = sse_events(await chat(client, workspace, owner, {"question": "Who won?"}))

    assert events == [
        ("sources", {"sources": []}),
        ("delta", {"text": NOT_FOUND}),
        (
            "done",
            {
                "answer": NOT_FOUND,
                "citations": [],
                "insufficient_context": True,
                "truncated": False,
                "reranked": True,
            },
        ),
    ]
    assert llm.calls == []


@pytest.mark.parametrize(
    "body", [{"question": ""}, {"question": "  "}, {"question": "x" * 2001}, {}, {"question": 7}]
)
async def test_invalid_questions_are_422(
    client: AsyncClient, owner: Caller, workspace: str, body: dict[str, object]
) -> None:
    assert_error(await chat(client, workspace, owner, body), 422, "validation_error")


async def test_a_model_failure_mid_stream_is_an_error_event_without_details(
    client: AsyncClient,
    owner: Caller,
    workspace: str,
    document: uuid.UUID,
    llm: FakeLLMClient,
) -> None:
    llm.deltas = ["Refunds ", "take"]
    llm.fail_with, llm.fail_after = TemporaryFailureError("internal details"), 1

    response = await chat(client, workspace, owner, {"question": "How long?"})

    events = sse_events(response)
    assert [name for name, _ in events] == ["sources", "delta", "error"]
    assert events[-1][1] == {
        "code": "chat_unavailable",
        "message": "Chat is temporarily unavailable.",
    }
    assert "internal details" not in response.text


async def test_a_search_outage_is_503_before_streaming(
    client: AsyncClient, owner: Caller, workspace: str, embedder: FakeEmbedder
) -> None:
    embedder.fail_with = TemporaryFailureError("The embedding service is unavailable.")

    assert_error(await chat(client, workspace, owner, {"question": "q"}), 503, "search_unavailable")


async def test_without_a_model_chat_is_503_but_non_members_still_get_404(
    app: FastAPI, client: AsyncClient, make_user: MakeUser, owner: Caller, workspace: str
) -> None:
    resources: AppResources = app.state.resources
    app.state.resources = replace(resources, llm=None)
    stranger = await make_user("Stranger")

    assert_error(await chat(client, workspace, owner, {"question": "q"}), 503, "chat_unavailable")
    assert_error(await chat(client, workspace, stranger, {"question": "q"}), 404, "not_found")


async def test_a_plain_member_may_ask(
    client: AsyncClient,
    make_user: MakeUser,
    add_member: AddMember,
    workspace: str,
    document: uuid.UUID,
) -> None:
    member = await make_user("Taras")
    await add_member(uuid.UUID(workspace), member, WorkspaceRole.MEMBER)

    events = sse_events(await chat(client, workspace, member, {"question": "How long?"}))

    assert events[-1][0] == "done"
