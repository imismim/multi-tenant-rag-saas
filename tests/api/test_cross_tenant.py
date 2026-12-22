"""A user of workspace A gets 404 for anything in workspace B, and B is left untouched."""

import uuid

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.domain.entities import WorkspaceRole
from tests.api.conftest import AddMember, Caller, MakeUser
from tests.api.helpers import assert_error, sse_events, upload
from tests.api.test_search import add_indexed_document, vector
from tests.fakes import (
    FakeEmbedder,
    FakeFileStorage,
    FakeIndexingQueue,
    FakeLLMClient,
    FakeReranker,
)

pytestmark = pytest.mark.db


@pytest.fixture
async def tenants(client: AsyncClient, make_user: MakeUser) -> tuple[Caller, Caller, str, str]:
    """Alice owns workspace A, Bob owns workspace B."""
    alice, bob = await make_user("Alice"), await make_user("Bob")
    a = await client.post("/workspaces", json={"name": "A"}, headers=alice.headers)
    b = await client.post("/workspaces", json={"name": "B"}, headers=bob.headers)
    return alice, bob, a.json()["id"], b.json()["id"]


async def test_list_never_shows_other_tenants(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, _, a, _ = tenants

    response = await client.get("/workspaces", headers=alice.headers)

    assert [w["id"] for w in response.json()] == [a]


async def test_get_other_workspace_is_404(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, _, _, b = tenants

    assert_error(await client.get(f"/workspaces/{b}", headers=alice.headers), 404, "not_found")


async def test_rename_other_workspace_is_404_and_changes_nothing(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, bob, _, b = tenants

    response = await client.patch(f"/workspaces/{b}", json={"name": "Pwned"}, headers=alice.headers)

    assert_error(response, 404, "not_found")
    assert (await client.get(f"/workspaces/{b}", headers=bob.headers)).json()["name"] == "B"


async def test_rename_other_workspace_with_invalid_body_is_still_404(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, _, _, b = tenants

    response = await client.patch(f"/workspaces/{b}", json={"name": ""}, headers=alice.headers)

    assert_error(response, 404, "not_found")


async def test_delete_other_workspace_is_404_and_changes_nothing(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, bob, _, b = tenants

    response = await client.delete(f"/workspaces/{b}", headers=alice.headers)

    assert_error(response, 404, "not_found")
    assert (await client.get(f"/workspaces/{b}", headers=bob.headers)).status_code == 200


# --- Members of another workspace ---


async def members_of(client: AsyncClient, workspace_id: str, caller: Caller) -> list[str]:
    response = await client.get(f"/workspaces/{workspace_id}/members", headers=caller.headers)
    return [m["email"] for m in response.json()]


async def test_list_other_workspace_members_is_404(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, _, _, b = tenants

    response = await client.get(f"/workspaces/{b}/members", headers=alice.headers)

    assert_error(response, 404, "not_found")


async def test_add_member_to_other_workspace_is_404_and_changes_nothing(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, bob, _, b = tenants

    response = await client.post(
        f"/workspaces/{b}/members",
        json={"email": alice.email, "role": "owner"},
        headers=alice.headers,
    )

    assert_error(response, 404, "not_found")
    assert await members_of(client, b, bob) == [bob.email]


async def test_change_role_in_other_workspace_is_404_and_changes_nothing(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, bob, _, b = tenants

    response = await client.patch(
        f"/workspaces/{b}/members/{bob.id}", json={"role": "member"}, headers=alice.headers
    )

    assert_error(response, 404, "not_found")
    listed = await client.get(f"/workspaces/{b}/members", headers=bob.headers)
    assert listed.json()[0]["role"] == "owner"


async def test_remove_member_of_other_workspace_is_404_and_changes_nothing(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, bob, _, b = tenants

    response = await client.delete(f"/workspaces/{b}/members/{bob.id}", headers=alice.headers)

    assert_error(response, 404, "not_found")
    assert await members_of(client, b, bob) == [bob.email]


async def test_acting_on_another_tenants_user_through_own_workspace_is_404(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, bob, a, b = tenants

    patch = await client.patch(
        f"/workspaces/{a}/members/{bob.id}", json={"role": "member"}, headers=alice.headers
    )
    delete = await client.delete(f"/workspaces/{a}/members/{bob.id}", headers=alice.headers)

    assert_error(patch, 404, "not_found")
    assert_error(delete, 404, "not_found")
    assert await members_of(client, b, bob) == [bob.email]


# --- Documents of another workspace ---


@pytest.fixture
async def documents(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> tuple[str, str]:
    """Alice's document in A and Bob's document in B."""
    alice, bob, a, b = tenants
    doc_a = await upload(client, a, alice.headers, "a.txt", b"Alice's notes")
    doc_b = await upload(client, b, bob.headers, "b.txt", b"Bob's notes")
    return doc_a.json()["id"], doc_b.json()["id"]


async def bob_can_still_read(client: AsyncClient, bob: Caller, b: str, doc_b: str) -> None:
    response = await client.get(f"/workspaces/{b}/documents/{doc_b}/file", headers=bob.headers)
    assert response.content == b"Bob's notes"


async def test_documents_of_other_workspace_are_404_for_every_endpoint(
    client: AsyncClient,
    tenants: tuple[Caller, Caller, str, str],
    documents: tuple[str, str],
) -> None:
    alice, bob, _, b = tenants
    _, doc_b = documents

    responses = [
        await client.get(f"/workspaces/{b}/documents", headers=alice.headers),
        await client.get(f"/workspaces/{b}/documents/{doc_b}", headers=alice.headers),
        await client.get(f"/workspaces/{b}/documents/{doc_b}/file", headers=alice.headers),
        await client.delete(f"/workspaces/{b}/documents/{doc_b}", headers=alice.headers),
        await client.post(f"/workspaces/{b}/documents/{doc_b}/reindex", headers=alice.headers),
    ]

    for response in responses:
        assert_error(response, 404, "not_found")
        assert "Bob" not in response.text
    await bob_can_still_read(client, bob, b, doc_b)


async def test_other_workspaces_document_ids_under_own_workspace_are_404(
    client: AsyncClient,
    tenants: tuple[Caller, Caller, str, str],
    documents: tuple[str, str],
) -> None:
    alice, bob, a, b = tenants
    _, doc_b = documents

    responses = [
        await client.get(f"/workspaces/{a}/documents/{doc_b}", headers=alice.headers),
        await client.get(f"/workspaces/{a}/documents/{doc_b}/file", headers=alice.headers),
        await client.delete(f"/workspaces/{a}/documents/{doc_b}", headers=alice.headers),
        await client.post(f"/workspaces/{a}/documents/{doc_b}/reindex", headers=alice.headers),
    ]

    for response in responses:
        assert_error(response, 404, "not_found")
    await bob_can_still_read(client, bob, b, doc_b)


async def test_member_of_both_workspaces_cannot_reach_a_document_through_the_wrong_one(
    client: AsyncClient,
    tenants: tuple[Caller, Caller, str, str],
    documents: tuple[str, str],
    add_member: AddMember,
) -> None:
    _, bob, a, b = tenants
    _, doc_b = documents
    await add_member(uuid.UUID(a), bob, WorkspaceRole.MEMBER)

    response = await client.get(f"/workspaces/{a}/documents/{doc_b}", headers=bob.headers)

    assert_error(response, 404, "not_found")
    await bob_can_still_read(client, bob, b, doc_b)


async def test_list_shows_only_own_workspaces_documents(
    client: AsyncClient,
    tenants: tuple[Caller, Caller, str, str],
    documents: tuple[str, str],
) -> None:
    alice, _, a, _ = tenants
    doc_a, _ = documents

    body = (await client.get(f"/workspaces/{a}/documents", headers=alice.headers)).json()

    assert ([d["id"] for d in body["items"]], body["total"]) == ([doc_a], 1)


async def test_upload_into_other_workspace_is_404_and_stores_nothing(
    client: AsyncClient,
    tenants: tuple[Caller, Caller, str, str],
    documents: tuple[str, str],
    file_storage: FakeFileStorage,
) -> None:
    alice, bob, _, b = tenants
    stored_before = dict(file_storage.files)

    response = await upload(client, b, alice.headers, "intruder.txt", b"intruder")

    assert_error(response, 404, "not_found")
    assert file_storage.files == stored_before
    listed = await client.get(f"/workspaces/{b}/documents", headers=bob.headers)
    assert listed.json()["total"] == 1


async def test_reindex_of_another_workspaces_document_enqueues_nothing_and_changes_nothing(
    client: AsyncClient,
    tenants: tuple[Caller, Caller, str, str],
    documents: tuple[str, str],
    indexing_queue: FakeIndexingQueue,
) -> None:
    alice, bob, a, b = tenants
    _, doc_b = documents
    indexing_queue.enqueued.clear()

    in_b = await client.post(f"/workspaces/{b}/documents/{doc_b}/reindex", headers=alice.headers)
    via_a = await client.post(f"/workspaces/{a}/documents/{doc_b}/reindex", headers=alice.headers)

    assert_error(in_b, 404, "not_found")
    assert_error(via_a, 404, "not_found")
    assert indexing_queue.enqueued == []
    response = await client.get(f"/workspaces/{b}/documents/{doc_b}", headers=bob.headers)
    assert response.json()["status"] == "pending"


# --- Search ---


async def test_search_in_other_workspace_is_404(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    alice, _, _, b = tenants

    response = await client.post(
        f"/workspaces/{b}/search", json={"query": "secret"}, headers=alice.headers
    )

    assert_error(response, 404, "not_found")


async def test_search_never_returns_other_tenants_chunks(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tenants: tuple[Caller, Caller, str, str],
    embedder: FakeEmbedder,
) -> None:
    """B's chunk matches the query by both words and vector; A's own chunk matches neither."""
    alice, bob, a, b = tenants
    embedder.query_vector = vector(0)
    await add_indexed_document(session_factory, b, "b.pdf", [("merger secret plans", vector(0))])
    await add_indexed_document(session_factory, a, "a.pdf", [("holiday photos", vector(1))])

    in_a = await client.post(
        f"/workspaces/{a}/search", json={"query": "merger secret"}, headers=alice.headers
    )
    in_b = await client.post(
        f"/workspaces/{b}/search", json={"query": "merger secret"}, headers=bob.headers
    )

    assert [r["text"] for r in in_a.json()["results"]] == ["holiday photos"]  # vector only
    assert [r["text"] for r in in_b.json()["results"]] == ["merger secret plans"]


async def test_search_needs_authentication(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    _, _, a, _ = tenants

    response = await client.post(f"/workspaces/{a}/search", json={"query": "q"})

    assert_error(response, 401, "invalid_token")


# --- Chat ---


async def test_chat_in_other_workspace_is_404(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str], llm: FakeLLMClient
) -> None:
    alice, _, _, b = tenants

    response = await client.post(
        f"/workspaces/{b}/chat", json={"question": "secret?"}, headers=alice.headers
    )

    assert_error(response, 404, "not_found")
    assert llm.calls == []


async def test_chat_never_uses_other_tenants_chunks(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    tenants: tuple[Caller, Caller, str, str],
    embedder: FakeEmbedder,
    reranker: FakeReranker,
    llm: FakeLLMClient,
) -> None:
    """B's chunk matches the question by words and vector; A's own chunk matches neither."""
    alice, _, a, b = tenants
    embedder.query_vector = vector(0)
    reranker.scores = {"merger secret plans": 0.9, "holiday photos": 0.9}
    await add_indexed_document(session_factory, b, "b.pdf", [("merger secret plans", vector(0))])
    own = await add_indexed_document(session_factory, a, "a.pdf", [("holiday photos", vector(1))])
    llm.deltas = ["Answer [1][2]."]

    response = await client.post(
        f"/workspaces/{a}/chat", json={"question": "merger secret"}, headers=alice.headers
    )

    events = sse_events(response)
    [source] = events[0][1]["sources"]
    assert (source["document_id"], source["text"]) == (str(own), "holiday photos")
    assert [c["document_id"] for c in events[-1][1]["citations"]] == [str(own)]
    assert "merger secret plans" not in response.text
    [(_, prompt)] = llm.calls
    assert "merger secret plans" not in prompt


async def test_chat_needs_authentication(
    client: AsyncClient, tenants: tuple[Caller, Caller, str, str]
) -> None:
    _, _, a, _ = tenants

    response = await client.post(f"/workspaces/{a}/chat", json={"question": "q"})

    assert_error(response, 401, "invalid_token")
