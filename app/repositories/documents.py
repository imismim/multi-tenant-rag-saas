import uuid

from sqlalchemy import ColumnElement, delete, func, select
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
