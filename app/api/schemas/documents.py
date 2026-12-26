import uuid
from datetime import datetime

from pydantic import BaseModel

from app.domain.entities import Document, DocumentPage, DocumentStatus


class DocumentResponse(BaseModel):
    """A document; its workspace is implied by the URL."""

    id: uuid.UUID
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    status: DocumentStatus
    error_message: str | None
    uploaded_by: uuid.UUID | None
    created_at: datetime
    updated_at: datetime
    chunk_count: int | None  # set while `ready`
    indexed_at: datetime | None  # when it last became `ready`

    @classmethod
    def of(cls, document: Document) -> "DocumentResponse":
        return cls(
            id=document.id,
            filename=document.filename,
            content_type=document.content_type,
            size_bytes=document.size_bytes,
            sha256=document.sha256,
            status=document.status,
            error_message=document.error_message,
            uploaded_by=document.uploaded_by,
            created_at=document.created_at,
            updated_at=document.updated_at,
            chunk_count=document.chunk_count,
            indexed_at=document.indexed_at,
        )


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int  # matches across all pages
    limit: int
    offset: int

    @classmethod
    def of(cls, page: DocumentPage, *, limit: int, offset: int) -> "DocumentListResponse":
        return cls(
            items=[DocumentResponse.of(document) for document in page.items],
            total=page.total,
            limit=limit,
            offset=offset,
        )
