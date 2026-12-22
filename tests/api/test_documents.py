import hashlib
import uuid
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.dependencies import AppResources
from app.db.models import DocumentModel
from app.domain.entities import DocumentStatus, WorkspaceRole
from tests.api.conftest import AddMember, Caller, MakeUser
from tests.api.helpers import assert_error, upload
from tests.fakes import FakeFileStorage, FakeIndexingQueue

pytestmark = pytest.mark.db

MAX = 1000
MULTIPART_OVERHEAD = 64 * 1024
PDF = b"%PDF-1.7\n" + b"x" * 200
DOCUMENT_FIELDS = {
    "id",
    "filename",
    "content_type",
    "size_bytes",
    "sha256",
    "status",
    "error_message",
    "uploaded_by",
    "created_at",
    "updated_at",
    "chunk_count",
    "indexed_at",
}


@pytest.fixture(autouse=True)
def small_upload_limit(app: FastAPI) -> None:
    resources: AppResources = app.state.resources
    settings = resources.settings.model_copy(update={"max_upload_bytes": MAX})
    app.state.resources = replace(resources, settings=settings)


@pytest.fixture
async def owner(make_user: MakeUser) -> Caller:
    return await make_user("Alice")


@pytest.fixture
async def workspace(client: AsyncClient, owner: Caller) -> str:
    response = await client.post("/workspaces", json={"name": "Research"}, headers=owner.headers)
    workspace_id: str = response.json()["id"]
    return workspace_id


def url(workspace_id: str, suffix: str = "") -> str:
    return f"/workspaces/{workspace_id}/documents{suffix}"


async def set_created_at(
    session_factory: async_sessionmaker[AsyncSession], document_id: str, value: datetime
) -> None:
    async with session_factory() as session:
        await session.execute(
            update(DocumentModel)
            .where(DocumentModel.id == uuid.UUID(document_id))
            .values(created_at=value)
        )
        await session.commit()


# --- Upload ---


async def test_upload_returns_202_with_the_pending_document(
    client: AsyncClient, owner: Caller, workspace: str, file_storage: FakeFileStorage
) -> None:
    response = await upload(
        client, workspace, owner.headers, "C:\\Users\\alice\\Report.PDF", PDF, "image/png"
    )

    assert response.status_code == 202, response.text
    body = response.json()
    assert set(body) == DOCUMENT_FIELDS
    assert body["filename"] == "Report.PDF"
    assert body["content_type"] == "application/pdf"  # from the extension, not the client
    assert body["size_bytes"] == len(PDF)
    assert body["sha256"] == hashlib.sha256(PDF).hexdigest()
    assert body["status"] == "pending"
    assert body["error_message"] is None
    assert body["uploaded_by"] == str(owner.id)
    assert (body["chunk_count"], body["indexed_at"]) == (None, None)
    assert file_storage.files == {f"{workspace}/{body['id']}": PDF}


async def test_a_plain_member_can_upload_read_and_delete(
    client: AsyncClient, make_user: MakeUser, add_member: AddMember, workspace: str
) -> None:
    grace = await make_user("Grace")
    await add_member(uuid.UUID(workspace), grace, WorkspaceRole.MEMBER)

    created = await upload(client, workspace, grace.headers)
    document_url = url(workspace, f"/{created.json()['id']}")

    assert created.status_code == 202
    assert (await client.get(url(workspace), headers=grace.headers)).status_code == 200
    assert (await client.get(document_url, headers=grace.headers)).status_code == 200
    assert (await client.get(f"{document_url}/file", headers=grace.headers)).status_code == 200
    assert (await client.delete(document_url, headers=grace.headers)).status_code == 204


async def test_duplicate_upload_is_409_naming_the_original_and_stores_nothing(
    client: AsyncClient, owner: Caller, workspace: str, file_storage: FakeFileStorage
) -> None:
    original = (await upload(client, workspace, owner.headers, "a.txt", b"same")).json()

    response = await upload(client, workspace, owner.headers, "b.txt", b"same")

    assert_error(response, 409, "duplicate_document")
    assert original["id"] in response.json()["error"]["message"]
    assert list(file_storage.files) == [f"{workspace}/{original['id']}"]


async def test_same_bytes_in_another_workspace_are_allowed(
    client: AsyncClient, owner: Caller, workspace: str
) -> None:
    other = (await client.post("/workspaces", json={"name": "B"}, headers=owner.headers)).json()
    await upload(client, workspace, owner.headers, "a.txt", b"same")

    assert (await upload(client, other["id"], owner.headers, "a.txt", b"same")).status_code == 202


@pytest.mark.parametrize(
    ("filename", "content", "status", "code"),
    [
        ("notes.docx", b"PK\x03\x04", 415, "unsupported_file_type"),
        ("fake.pdf", b"<html></html>", 415, "unsupported_file_type"),
        ("latin1.txt", b"caf\xe9", 415, "unsupported_file_type"),
        ("empty.md", b"", 422, "empty_file"),
        ("big.txt", b"a" * (MAX + 1), 413, "file_too_large"),
    ],
)
async def test_invalid_uploads_are_rejected_and_store_nothing(
    client: AsyncClient,
    owner: Caller,
    workspace: str,
    file_storage: FakeFileStorage,
    filename: str,
    content: bytes,
    status: int,
    code: str,
) -> None:
    response = await upload(client, workspace, owner.headers, filename, content)

    assert_error(response, status, code)
    assert file_storage.files == {}
    listed = await client.get(url(workspace), headers=owner.headers)
    assert listed.json()["total"] == 0


async def test_exactly_max_bytes_is_accepted(
    client: AsyncClient, owner: Caller, workspace: str
) -> None:
    response = await upload(client, workspace, owner.headers, "big.txt", b"a" * MAX)

    assert response.status_code == 202


async def test_missing_file_field_is_a_validation_error(
    client: AsyncClient, owner: Caller, workspace: str
) -> None:
    response = await client.post(url(workspace), data={"other": "x"}, headers=owner.headers)

    assert_error(response, 422, "validation_error")


async def test_oversize_content_length_is_413_without_reading_the_body(
    client: AsyncClient, owner: Caller, workspace: str, file_storage: FakeFileStorage
) -> None:
    body_read = False

    async def body() -> AsyncIterator[bytes]:
        nonlocal body_read
        body_read = True
        yield b"never needed"

    response = await client.post(
        url(workspace),
        content=body(),
        headers={
            **owner.headers,
            "Content-Type": "multipart/form-data; boundary=x",
            "Content-Length": str(MAX + MULTIPART_OVERHEAD + 1),
        },
    )

    assert_error(response, 413, "file_too_large")
    assert body_read is False
    assert file_storage.files == {}


async def test_missing_content_length_is_413(
    client: AsyncClient, owner: Caller, workspace: str
) -> None:
    async def body() -> AsyncIterator[bytes]:  # streamed: chunked, no Content-Length
        yield b"--x--\r\n"

    response = await client.post(
        url(workspace),
        content=body(),
        headers={**owner.headers, "Content-Type": "multipart/form-data; boundary=x"},
    )

    assert_error(response, 413, "file_too_large")


async def test_upload_requires_a_token(client: AsyncClient, workspace: str) -> None:
    assert_error(await upload(client, workspace, {}), 401, "invalid_token")


# --- List ---


async def test_list_is_newest_first_with_status_filter_pagination_and_total(
    client: AsyncClient,
    owner: Caller,
    workspace: str,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    ids = [
        (await upload(client, workspace, owner.headers, f"{i}.txt", f"doc {i}".encode())).json()[
            "id"
        ]
        for i in range(3)
    ]
    # All requests share the test transaction, so now() is the same for every row.
    start = datetime(2026, 12, 1, tzinfo=UTC)
    for i, document_id in enumerate(ids):
        await set_created_at(session_factory, document_id, start + timedelta(hours=i))
    newest_first = ids[::-1]

    response = await client.get(url(workspace), headers=owner.headers)
    assert response.status_code == 200
    body = response.json()
    assert [d["id"] for d in body["items"]] == newest_first
    assert (body["total"], body["limit"], body["offset"]) == (3, 50, 0)
    assert set(body["items"][0]) == DOCUMENT_FIELDS

    body = (await client.get(url(workspace, "?limit=1&offset=1"), headers=owner.headers)).json()
    assert [d["id"] for d in body["items"]] == newest_first[1:2]
    assert (body["total"], body["limit"], body["offset"]) == (3, 1, 1)

    pending = await client.get(url(workspace, "?status=pending"), headers=owner.headers)
    ready = await client.get(url(workspace, "?status=ready"), headers=owner.headers)
    assert pending.json()["total"] == 3
    assert (ready.json()["items"], ready.json()["total"]) == ([], 0)


@pytest.mark.parametrize("query", ["?status=done", "?limit=0", "?limit=101", "?offset=-1"])
async def test_list_rejects_invalid_parameters(
    client: AsyncClient, owner: Caller, workspace: str, query: str
) -> None:
    response = await client.get(url(workspace, query), headers=owner.headers)

    assert_error(response, 422, "validation_error")


async def test_list_accepts_the_maximum_limit(
    client: AsyncClient, owner: Caller, workspace: str
) -> None:
    response = await client.get(url(workspace, "?limit=100"), headers=owner.headers)

    assert response.json()["limit"] == 100


# --- Get, download, delete ---


async def test_get_returns_the_document(client: AsyncClient, owner: Caller, workspace: str) -> None:
    created = (await upload(client, workspace, owner.headers)).json()

    response = await client.get(url(workspace, f"/{created['id']}"), headers=owner.headers)

    assert response.status_code == 200
    assert response.json() == created


async def test_unknown_document_is_404(client: AsyncClient, owner: Caller, workspace: str) -> None:
    missing = uuid.uuid4()

    for response in [
        await client.get(url(workspace, f"/{missing}"), headers=owner.headers),
        await client.get(url(workspace, f"/{missing}/file"), headers=owner.headers),
        await client.delete(url(workspace, f"/{missing}"), headers=owner.headers),
    ]:
        assert_error(response, 404, "not_found")


async def test_download_returns_the_bytes_with_safe_headers(
    client: AsyncClient, owner: Caller, workspace: str
) -> None:
    # Non-ASCII, `;` and `:` would break a plain `filename=` parameter. (Clients send `"` as
    # %22 in multipart filenames, so it is not tested here.)
    filename = "звіт; X-Injected: 1.pdf"
    created = (await upload(client, workspace, owner.headers, filename, PDF)).json()

    response = await client.get(url(workspace, f"/{created['id']}/file"), headers=owner.headers)

    assert response.status_code == 200
    assert response.content == PDF
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"] == (
        "attachment; filename*=UTF-8''%D0%B7%D0%B2%D1%96%D1%82%3B%20X-Injected%3A%201.pdf"
    )
    assert response.headers["x-content-type-options"] == "nosniff"


async def test_download_of_text_declares_utf8(
    client: AsyncClient, owner: Caller, workspace: str
) -> None:
    created = (await upload(client, workspace, owner.headers, "a.md", "# Привіт".encode())).json()

    response = await client.get(url(workspace, f"/{created['id']}/file"), headers=owner.headers)

    assert response.headers["content-type"] == "text/markdown; charset=utf-8"
    assert response.text == "# Привіт"


async def test_delete_removes_the_row_and_the_file(
    client: AsyncClient, owner: Caller, workspace: str, file_storage: FakeFileStorage
) -> None:
    created = (await upload(client, workspace, owner.headers)).json()

    response = await client.delete(url(workspace, f"/{created['id']}"), headers=owner.headers)

    assert response.status_code == 204
    assert response.content == b""
    assert_error(
        await client.get(url(workspace, f"/{created['id']}"), headers=owner.headers),
        404,
        "not_found",
    )
    assert file_storage.files == {}


async def test_deleting_the_workspace_deletes_its_document_rows(
    client: AsyncClient,
    owner: Caller,
    workspace: str,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    await upload(client, workspace, owner.headers)

    assert (
        await client.delete(f"/workspaces/{workspace}", headers=owner.headers)
    ).status_code == 204

    async with session_factory() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(DocumentModel)
            .where(DocumentModel.workspace_id == uuid.UUID(workspace))
        )
    assert count == 0


# --- Indexing: enqueue on upload, reindex ---


async def set_status(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: str,
    status: DocumentStatus,
    **values: object,
) -> None:
    async with session_factory() as session:
        await session.execute(
            update(DocumentModel)
            .where(DocumentModel.id == uuid.UUID(document_id))
            .values(status=status, **values)
        )
        await session.commit()


async def test_upload_enqueues_the_document_once(
    client: AsyncClient, owner: Caller, workspace: str, indexing_queue: FakeIndexingQueue
) -> None:
    document = (await upload(client, workspace, owner.headers)).json()

    assert indexing_queue.enqueued == [(uuid.UUID(workspace), uuid.UUID(document["id"]))]


async def test_failed_uploads_enqueue_nothing(
    client: AsyncClient, owner: Caller, workspace: str, indexing_queue: FakeIndexingQueue
) -> None:
    await upload(client, workspace, owner.headers, "a.txt", b"same")
    indexing_queue.enqueued.clear()

    duplicate = await upload(client, workspace, owner.headers, "b.txt", b"same")
    invalid = await upload(client, workspace, owner.headers, "c.docx", b"text")

    assert (duplicate.status_code, invalid.status_code) == (409, 415)
    assert indexing_queue.enqueued == []


async def test_an_enqueue_failure_still_returns_202_with_a_pending_document(
    client: AsyncClient, owner: Caller, workspace: str, indexing_queue: FakeIndexingQueue
) -> None:
    indexing_queue.fail_with = ConnectionError("broker down")

    response = await upload(client, workspace, owner.headers)

    assert response.status_code == 202, response.text
    document_url = url(workspace, f"/{response.json()['id']}")
    assert (await client.get(document_url, headers=owner.headers)).json()["status"] == "pending"


@pytest.mark.parametrize(
    "status", [DocumentStatus.PENDING, DocumentStatus.READY, DocumentStatus.FAILED]
)
async def test_reindex_returns_202_with_the_pending_document_and_enqueues_it(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    owner: Caller,
    workspace: str,
    indexing_queue: FakeIndexingQueue,
    status: DocumentStatus,
) -> None:
    document = (await upload(client, workspace, owner.headers)).json()
    await set_status(session_factory, document["id"], status, error_message="Old error.")
    indexing_queue.enqueued.clear()

    response = await client.post(
        url(workspace, f"/{document['id']}/reindex"), headers=owner.headers
    )

    assert response.status_code == 202, response.text
    body = response.json()
    assert set(body) == DOCUMENT_FIELDS
    assert (body["id"], body["status"], body["error_message"]) == (document["id"], "pending", None)
    assert indexing_queue.enqueued == [(uuid.UUID(workspace), uuid.UUID(document["id"]))]


async def test_reindex_while_processing_is_409_and_enqueues_nothing(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
    owner: Caller,
    workspace: str,
    indexing_queue: FakeIndexingQueue,
) -> None:
    document = (await upload(client, workspace, owner.headers)).json()
    await set_status(session_factory, document["id"], DocumentStatus.PROCESSING)
    indexing_queue.enqueued.clear()

    response = await client.post(
        url(workspace, f"/{document['id']}/reindex"), headers=owner.headers
    )

    assert_error(response, 409, "document_processing")
    assert indexing_queue.enqueued == []
    document_url = url(workspace, f"/{document['id']}")
    assert (await client.get(document_url, headers=owner.headers)).json()["status"] == "processing"


async def test_reindex_of_unknown_document_is_404(
    client: AsyncClient, owner: Caller, workspace: str, indexing_queue: FakeIndexingQueue
) -> None:
    response = await client.post(url(workspace, f"/{uuid.uuid4()}/reindex"), headers=owner.headers)

    assert_error(response, 404, "not_found")
    assert indexing_queue.enqueued == []


async def test_a_plain_member_can_reindex(
    client: AsyncClient,
    make_user: MakeUser,
    add_member: AddMember,
    owner: Caller,
    workspace: str,
) -> None:
    grace = await make_user("Grace")
    await add_member(uuid.UUID(workspace), grace, WorkspaceRole.MEMBER)
    document = (await upload(client, workspace, owner.headers)).json()

    response = await client.post(
        url(workspace, f"/{document['id']}/reindex"), headers=grace.headers
    )

    assert response.status_code == 202, response.text


async def test_reindex_requires_a_token(client: AsyncClient, owner: Caller, workspace: str) -> None:
    document = (await upload(client, workspace, owner.headers)).json()

    response = await client.post(url(workspace, f"/{document['id']}/reindex"))

    assert_error(response, 401, "invalid_token")
