import uuid
from typing import Any

from sqlalchemy import ColumnElement, delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DOCUMENTS_CONTENT_UNIQUE, DocumentModel
from app.domain.entities import Document, DocumentPage, DocumentStatus
from app.domain.errors import ConflictError


def _to_entity(model: DocumentModel) -> Document:
    return Document(
        id=model.id,
        workspace_id=model.workspace_id,
        filename=model.filename,
        content_type=model.content_type,
        size_bytes=model.size_bytes,
        sha256=model.sha256,
        status=model.status,
        error_message=model.error_message,
        uploaded_by=model.uploaded_by,
        created_at=model.created_at,
        updated_at=model.updated_at,
        chunk_count=model.chunk_count,
        indexed_at=model.indexed_at,
    )


class DocumentRepository:
    """Every method takes `workspace_id` and filters by it."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(
        self,
        workspace_id: uuid.UUID,
        *,
        document_id: uuid.UUID,
        filename: str,
        content_type: str,
        size_bytes: int,
        sha256: str,
        uploaded_by: uuid.UUID | None,
    ) -> Document:
        """Insert a `pending` document.

        Raise `ConflictError("duplicate_document")`, naming the existing document, if the
        workspace already holds a document with the same content.
        """
        model = DocumentModel(
            id=document_id,
            workspace_id=workspace_id,
            filename=filename,
            content_type=content_type,
            size_bytes=size_bytes,
            sha256=sha256,
            uploaded_by=uploaded_by,
        )
        try:
            # A savepoint, so a duplicate leaves the surrounding transaction usable.
            async with self._session.begin_nested():
                self._session.add(model)
        except IntegrityError as exc:
            if DOCUMENTS_CONTENT_UNIQUE in str(exc.orig):
                existing_id = await self._session.scalar(
                    select(DocumentModel.id).where(
                        DocumentModel.workspace_id == workspace_id, DocumentModel.sha256 == sha256
                    )
                )
                raise ConflictError(
                    f"This file is already in the workspace as document {existing_id}.",
                    code="duplicate_document",
                ) from exc
            raise
        return _to_entity(model)

    async def get(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> Document | None:
        # A query, not session.get(): the identity map could still hold a row the DB
        # already removed through a cascade.
        model = await self._session.scalar(
            select(DocumentModel).where(
                DocumentModel.workspace_id == workspace_id, DocumentModel.id == document_id
            )
        )
        return _to_entity(model) if model is not None else None

    async def list_documents(
        self,
        workspace_id: uuid.UUID,
        *,
        status: DocumentStatus | None,
        limit: int,
        offset: int,
    ) -> DocumentPage:
        """Newest first; `total` counts every match, not just this page."""
        conditions: list[ColumnElement[bool]] = [DocumentModel.workspace_id == workspace_id]
        if status is not None:
            conditions.append(DocumentModel.status == status)
        total = await self._session.scalar(
            select(func.count()).select_from(DocumentModel).where(*conditions)
        )
        models = await self._session.scalars(
            select(DocumentModel)
            .where(*conditions)
            .order_by(DocumentModel.created_at.desc(), DocumentModel.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return DocumentPage(items=[_to_entity(model) for model in models], total=total or 0)

    async def delete(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> bool:
        """Hard delete. Return whether the workspace had that document."""
        deleted = await self._session.scalar(
            delete(DocumentModel)
            .where(DocumentModel.workspace_id == workspace_id, DocumentModel.id == document_id)
            .returning(DocumentModel.id)
        )
        return deleted is not None

    # --- Indexing state ---

    async def claim(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> Document | None:
        """Mark the document `processing` (whatever its status) and return it.

        None if the workspace has no such document. The UPDATE locks the row until the
        transaction ends.
        """
        return await self._update(
            workspace_id,
            document_id,
            status=DocumentStatus.PROCESSING,
            chunk_count=None,
            indexed_at=None,
        )

    async def get_for_update(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID
    ) -> Document | None:
        """Like `get`, but locks the row (SELECT ... FOR UPDATE) until the transaction ends."""
        model = await self._session.scalar(
            select(DocumentModel)
            .where(DocumentModel.workspace_id == workspace_id, DocumentModel.id == document_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return _to_entity(model) if model is not None else None

    async def mark_ready(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID, *, chunk_count: int
    ) -> None:
        await self._update(
            workspace_id,
            document_id,
            status=DocumentStatus.READY,
            error_message=None,
            chunk_count=chunk_count,
            indexed_at=func.now(),
        )

    async def mark_failed(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID, *, error_message: str
    ) -> None:
        await self._update(
            workspace_id,
            document_id,
            status=DocumentStatus.FAILED,
            error_message=error_message,
            chunk_count=None,
            indexed_at=None,
        )

    async def mark_pending(
        self, workspace_id: uuid.UUID, document_id: uuid.UUID
    ) -> Document | None:
        """Queue the document for indexing again, unless it is `processing` right now.

        None if the workspace has no such document or it is `processing`; one atomic
        UPDATE, so a worker claiming it concurrently cannot be overwritten.
        """
        return await self._update(
            workspace_id,
            document_id,
            DocumentModel.status != DocumentStatus.PROCESSING,
            status=DocumentStatus.PENDING,
            error_message=None,
            chunk_count=None,
            indexed_at=None,
        )

    async def _update(
        self,
        workspace_id: uuid.UUID,
        document_id: uuid.UUID,
        *conditions: ColumnElement[bool],
        **values: Any,  # Any: column values of mixed types, checked by SQLAlchemy
    ) -> Document | None:
        model = await self._session.scalar(
            update(DocumentModel)
            .where(
                DocumentModel.workspace_id == workspace_id,
                DocumentModel.id == document_id,
                *conditions,
            )
            .values(**values)
            .returning(DocumentModel)
            .execution_options(populate_existing=True)
        )
        return _to_entity(model) if model is not None else None
