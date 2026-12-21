import hashlib
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocumentModel
from app.domain.entities import Document, DocumentStatus, User, Workspace
from app.domain.errors import ConflictError
from app.repositories.documents import DocumentRepository
from app.repositories.users import UserRepository
from app.repositories.workspaces import WorkspaceRepository

pytestmark = pytest.mark.db

PENDING, READY = DocumentStatus.PENDING, DocumentStatus.READY


@pytest.fixture
def documents(session: AsyncSession) -> DocumentRepository:
    return DocumentRepository(session)


@pytest.fixture
async def ada(session: AsyncSession) -> User:
    return await UserRepository(session).add(
        email="ada@example.com", name="Ada", password_hash="unused"
    )


@pytest.fixture
async def workspace(session: AsyncSession) -> Workspace:
    return await WorkspaceRepository(session).add(name="Research")


@pytest.fixture
async def other(session: AsyncSession) -> Workspace:
    return await WorkspaceRepository(session).add(name="Other")


async def add(
    documents: DocumentRepository,
    workspace_id: uuid.UUID,
    content: bytes = b"content",
    uploaded_by: uuid.UUID | None = None,
) -> Document:
    return await documents.add(
        workspace_id,
        document_id=uuid.uuid4(),
        filename="notes.md",
        content_type="text/markdown",
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        uploaded_by=uploaded_by,
    )


async def set_row(session: AsyncSession, document_id: uuid.UUID, **values: object) -> None:
    await session.execute(
        update(DocumentModel).where(DocumentModel.id == document_id).values(**values)
    )


async def test_add_and_get_document(
    documents: DocumentRepository, workspace: Workspace, ada: User
) -> None:
    document_id = uuid.uuid4()

    created = await documents.add(
        workspace.id,
        document_id=document_id,
        filename="Report 2026.pdf",
        content_type="application/pdf",
        size_bytes=1234,
        sha256="a" * 64,
        uploaded_by=ada.id,
    )

    assert created.id == document_id
    assert created.workspace_id == workspace.id
    assert (created.filename, created.content_type) == ("Report 2026.pdf", "application/pdf")
    assert (created.size_bytes, created.sha256) == (1234, "a" * 64)
    assert created.status is PENDING
    assert created.error_message is None
    assert created.uploaded_by == ada.id
    assert created.created_at.tzinfo is not None
    assert created.updated_at == created.created_at
    assert await documents.get(workspace.id, document_id) == created


async def test_get_is_scoped_to_the_workspace(
    documents: DocumentRepository, workspace: Workspace, other: Workspace
) -> None:
    document = await add(documents, workspace.id)

    assert await documents.get(other.id, document.id) is None
    assert await documents.get(workspace.id, uuid.uuid4()) is None


async def test_same_content_twice_in_a_workspace_is_a_conflict_naming_the_original(
    documents: DocumentRepository, workspace: Workspace
) -> None:
    original = await add(documents, workspace.id, b"same bytes")

    with pytest.raises(ConflictError) as exc_info:
        await add(documents, workspace.id, b"same bytes")

    assert exc_info.value.code == "duplicate_document"
    assert str(original.id) in exc_info.value.message
    # A savepoint, so the session stays usable after the conflict.
    assert (await add(documents, workspace.id, b"other bytes")).status is PENDING


async def test_same_content_in_another_workspace_is_allowed(
    documents: DocumentRepository, workspace: Workspace, other: Workspace
) -> None:
    await add(documents, workspace.id, b"same bytes")

    assert (await add(documents, other.id, b"same bytes")).workspace_id == other.id


async def test_list_is_newest_first_with_total_and_pagination(
    session: AsyncSession, documents: DocumentRepository, workspace: Workspace, other: Workspace
) -> None:
    # Inside one test transaction now() never changes, so give each row its own time.
    start = datetime(2026, 12, 1, tzinfo=UTC)
    created = [await add(documents, workspace.id, f"doc {i}".encode()) for i in range(3)]
    for i, document in enumerate(created):
        await set_row(session, document.id, created_at=start + timedelta(hours=i))
    await add(documents, other.id, b"elsewhere")
    newest_first = [d.id for d in reversed(created)]

    page = await documents.list_documents(workspace.id, status=None, limit=50, offset=0)
    assert [d.id for d in page.items] == newest_first
    assert page.total == 3

    page = await documents.list_documents(workspace.id, status=None, limit=2, offset=1)
    assert [d.id for d in page.items] == newest_first[1:]
    assert page.total == 3

    page = await documents.list_documents(workspace.id, status=None, limit=2, offset=5)
    assert (page.items, page.total) == ([], 3)


async def test_list_filters_by_status(
    session: AsyncSession, documents: DocumentRepository, workspace: Workspace
) -> None:
    pending = await add(documents, workspace.id, b"one")
    ready = await add(documents, workspace.id, b"two")
    await set_row(session, ready.id, status=READY)

    ready_page = await documents.list_documents(workspace.id, status=READY, limit=50, offset=0)
    pending_page = await documents.list_documents(workspace.id, status=PENDING, limit=50, offset=0)

    assert ([d.id for d in ready_page.items], ready_page.total) == ([ready.id], 1)
    assert ([d.id for d in pending_page.items], pending_page.total) == ([pending.id], 1)


async def test_delete_is_scoped_to_the_workspace(
    documents: DocumentRepository, workspace: Workspace, other: Workspace
) -> None:
    document = await add(documents, workspace.id)

    assert await documents.delete(other.id, document.id) is False
    assert await documents.get(workspace.id, document.id) is not None

    assert await documents.delete(workspace.id, document.id) is True
    assert await documents.get(workspace.id, document.id) is None
    assert await documents.delete(workspace.id, document.id) is False


async def test_deleting_a_workspace_deletes_its_documents(
    session: AsyncSession, documents: DocumentRepository, workspace: Workspace
) -> None:
    document = await add(documents, workspace.id)

    await WorkspaceRepository(session).delete(workspace.id)

    assert await documents.get(workspace.id, document.id) is None


async def test_deleting_the_uploader_keeps_the_document(
    session: AsyncSession, documents: DocumentRepository, workspace: Workspace, ada: User
) -> None:
    document = await add(documents, workspace.id, uploaded_by=ada.id)

    await session.execute(text("DELETE FROM users WHERE id = :id"), {"id": ada.id})
    session.expire_all()

    kept = await documents.get(workspace.id, document.id)
    assert kept is not None
    assert kept.uploaded_by is None
