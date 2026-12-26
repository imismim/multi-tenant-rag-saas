import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from starlette.datastructures import UploadFile

from app.api.dependencies import require_role
from app.api.schemas.documents import DocumentListResponse, DocumentResponse
from app.core.dependencies import Resources, get_document_service
from app.domain.entities import DocumentStatus, Membership, WorkspaceRole
from app.domain.errors import InvalidInputError, PayloadTooLargeError
from app.services.documents import DocumentService

router = APIRouter(prefix="/workspaces/{workspace_id}/documents", tags=["documents"])

Documents = Annotated[DocumentService, Depends(get_document_service)]
AsMember = Annotated[Membership, Depends(require_role(WorkspaceRole.MEMBER))]

# Allowance for the multipart framing around the file (boundaries, part headers).
MULTIPART_OVERHEAD_BYTES = 64 * 1024
UPLOAD_CHUNK_BYTES = 64 * 1024

# Any: OpenAPI fragments are free-form JSON.
_UPLOAD_REQUEST_BODY: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}


def limit_upload_size(request: Request, resources: Resources) -> None:
    """Reject a request whose declared size is too big before its body is read.

    The endpoint reads the form itself, after this check: FastAPI would otherwise parse
    (and spool) the whole multipart body before running any dependency.
    """
    max_bytes = resources.settings.max_upload_bytes
    declared = request.headers.get("content-length", "")
    if not declared.isdigit() or int(declared) > max_bytes + MULTIPART_OVERHEAD_BYTES:
        raise PayloadTooLargeError(
            f"Uploads need a Content-Length header; the file may have at most {max_bytes} bytes."
        )


UploadSizeLimit = Annotated[None, Depends(limit_upload_size)]


async def _chunks(file: UploadFile) -> AsyncIterator[bytes]:
    while chunk := await file.read(UPLOAD_CHUNK_BYTES):
        yield chunk


# `actor` comes before the size limit: non-members get 404 whatever they send.
@router.post("", status_code=status.HTTP_202_ACCEPTED, openapi_extra=_UPLOAD_REQUEST_BODY)
async def upload_document(
    request: Request, actor: AsMember, _: UploadSizeLimit, documents: Documents
) -> DocumentResponse:
    """Upload one file (multipart field `file`). It is stored, recorded as `pending` and
    queued for indexing."""
    async with request.form(max_files=1) as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise InvalidInputError("Send the file as the multipart/form-data field 'file'.")
        document = await documents.upload(actor, file.filename or "", _chunks(file))
    return DocumentResponse.of(document)


@router.get("")
async def list_documents(
    actor: AsMember,
    documents: Documents,
    status_filter: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    """The workspace's documents, newest first."""
    page = await documents.list_documents(actor, status=status_filter, limit=limit, offset=offset)
    return DocumentListResponse.of(page, limit=limit, offset=offset)


@router.get("/{document_id}")
async def get_document(
    document_id: uuid.UUID, actor: AsMember, documents: Documents
) -> DocumentResponse:
    return DocumentResponse.of(await documents.get(actor, document_id))


@router.get("/{document_id}/file", response_class=StreamingResponse)
async def download_document(
    document_id: uuid.UUID, actor: AsMember, documents: Documents
) -> StreamingResponse:
    """The original file, as an attachment."""
    download = await documents.download(actor, document_id)
    # RFC 6266 / 5987: the percent-encoded name cannot break out of the header.
    filename = quote(download.document.filename, safe="")
    return StreamingResponse(
        download.chunks,
        media_type=download.document.content_type,
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename}",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID, actor: AsMember, documents: Documents
) -> Response:
    await documents.delete(actor, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{document_id}/reindex", status_code=status.HTTP_202_ACCEPTED)
async def reindex_document(
    document_id: uuid.UUID, actor: AsMember, documents: Documents
) -> DocumentResponse:
    """Index the document again. 409 `document_processing` while it is being indexed.

    A `ready` document keeps its chunks until the new run replaces them.
    """
    return DocumentResponse.of(await documents.reindex(actor, document_id))
