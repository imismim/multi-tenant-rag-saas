# Phase 2 spec: document upload

Goal: a workspace member uploads a file, gets back a `pending` document, and can list, read,
download and delete documents. Files are stored per workspace. A user who is not a member of
the workspace gets 404 on everything in it.

Branch: `feature/document-upload` (from `develop`).

Phase 2 does **not** enqueue indexing; the upload only creates the `pending` row and stores the
file. Enqueueing, parsing and status transitions are Phase 3 (`feature/ingestion-pipeline`).

## Decisions (from the spec interview, 2026-12-21)

| Topic | Decision |
|---|---|
| Accepted types | PDF (`.pdf`), plain text (`.txt`), Markdown (`.md`) |
| Max size | 20 MB per file (`MAX_UPLOAD_BYTES`) |
| Type validation | Extension must be allowed **and** the content must match it; client `Content-Type` is ignored |
| Storage | Local disk behind the `FileStorage` port; a Docker volume for the `web` container |
| Storage path | `<STORAGE_ROOT>/<workspace_id>/<document_id>`; the original filename is never used in paths |
| Permissions | Any member may upload, list, read, download and delete any document |
| Duplicates | Same bytes in the same workspace -> 409 `duplicate_document` (unique `(workspace_id, sha256)`) |
| Upload response | `202 Accepted` with the `pending` document |
| Statuses | Postgres enum `document_status`: `pending`, `processing`, `ready`, `failed` (all four created now so Phase 3 needs no enum migration) |
| Delete | Hard delete of the row and the stored file |
| List | Filter by `status`; `limit`/`offset` pagination (default 50, max 100), newest first |

## New dependency

- `python-multipart`: required by FastAPI to parse `multipart/form-data` uploads (`UploadFile`).
  No PDF library in this phase: the PDF check is a signature check (see "Validation").

## Config (`core/config.py`, listed in `.env.example`)

| Variable | Default | Notes |
|---|---|---|
| `STORAGE_ROOT` | `var/storage` | Relative paths resolve from the working directory. Created on startup if missing. In Docker: `/data/storage` on a named volume `storage`. |
| `MAX_UPLOAD_BYTES` | `20971520` (20 MB) | Size of the file itself, not the multipart body |

`var/` is added to `.gitignore`.

## Data model (one Alembic migration: `0004`)

`documents` (tenant data)
- `id` UUID PK
- `workspace_id` UUID FK -> `workspaces.id` ON DELETE CASCADE, not null
- `filename` text (1-255 chars): original name, basename only, as given by the client
- `content_type` text: set by the server from the extension
  (`application/pdf`, `text/plain`, `text/markdown`)
- `size_bytes` bigint, > 0
- `sha256` text (64 hex chars)
- `status` enum `document_status`, default `pending`
- `error_message` text, nullable (filled by Phase 3 on `failed`)
- `uploaded_by` UUID FK -> `users.id` ON DELETE SET NULL, nullable
- `created_at`, `updated_at` timestamptz default now()

Indexes:
- unique `(workspace_id, sha256)`: duplicate detection; its leading column also serves
  `workspace_id` lookups.
- `(workspace_id, created_at DESC)`: list ordering.
- `(workspace_id, status)`: status filter.
- `uploaded_by` (FK).

Domain: `Document` entity and `DocumentStatus` enum in `domain/`; the repository maps rows to them.
Every `DocumentRepository` method takes `workspace_id` and filters by it.

## Storage port

`FileStorage` Protocol in `domain/ports.py` (one of the four ports named in CLAUDE.md):

```python
class FileStorage(Protocol):
    async def save(self, key: str, chunks: AsyncIterator[bytes]) -> None: ...
    def open(self, key: str) -> AsyncIterator[bytes]: ...  # NotFoundError if missing
    async def delete(self, key: str) -> None: ...  # missing key is not an error
```

- Key: `"<workspace_id>/<document_id>"`, built by the service from ids only.
- `LocalFileStorage(root)` in `adapters/`: writes to a temp file in the same directory, then
  renames, so a partial upload never appears under the final key; removes the temp file if the
  stream raises. File I/O runs in `asyncio.to_thread` (no new dependency). Rejects keys that would
  resolve outside `root`.
- Unit tests use an in-memory fake; the local adapter gets tests against `tmp_path`.

## Validation (in the service, while streaming)

1. **Before reading the body** (API dependency): no `Content-Length` or
   `Content-Length > MAX_UPLOAD_BYTES + 64 KiB` (multipart overhead) -> 413 `file_too_large`.
   Starlette spools the whole body before the endpoint runs, so this is the guard against huge
   requests.
2. Filename: basename only (strip any path), 1-255 chars, extension (case-insensitive) in
   `.pdf`, `.txt`, `.md` -> otherwise 415 `unsupported_file_type`.
3. While streaming to storage, the service counts bytes and computes SHA-256:
   - more than `MAX_UPLOAD_BYTES` -> 413 `file_too_large`
   - 0 bytes -> 422 `empty_file`
   - `.pdf`: content must start with `%PDF-` -> otherwise 415 `unsupported_file_type`
   - `.txt` / `.md`: content must be valid UTF-8 (incremental decoder) without NUL bytes ->
     otherwise 415 `unsupported_file_type`
4. Any failure removes what was stored.

## Upload flow and consistency

1. Generate `document_id`; stream the file to storage under its key (validating as above).
2. Insert the `documents` row (`pending`) in the request transaction.
   Unique violation on `(workspace_id, sha256)` -> delete the stored file and return 409
   `duplicate_document`; the message names the existing document id.
3. If the transaction fails after the file was written, the stored file is deleted (best effort,
   logged by key, never by filename).

Delete: delete the row in the transaction; after the commit, delete the file (best effort; a
failure is logged and leaves an orphan file, never an orphan row). Orphan cleanup is out of scope.

## Endpoints

All under `/workspaces/{workspace_id}/documents`, all require a bearer token and
`require_role(member)` (non-member or unknown workspace -> 404 `not_found`).

| Method and path | Success | Errors |
|---|---|---|
| `POST /workspaces/{id}/documents` (multipart, field `file`) | 202 document | 409 `duplicate_document`, 413 `file_too_large`, 415 `unsupported_file_type`, 422 `empty_file` / `validation_error` |
| `GET /workspaces/{id}/documents?status=&limit=&offset=` | 200 `{items: [document], total, limit, offset}` | 422 invalid status / limit |
| `GET /workspaces/{id}/documents/{doc_id}` | 200 document | 404 `not_found` |
| `GET /workspaces/{id}/documents/{doc_id}/file` | 200 file stream | 404 `not_found` |
| `DELETE /workspaces/{id}/documents/{doc_id}` | 204 | 404 `not_found` |

Document body: `{id, filename, content_type, size_bytes, sha256, status, error_message,
uploaded_by, created_at, updated_at}`. `workspace_id` is implied by the URL and not repeated.

Download headers: `Content-Type` = stored `content_type`;
`Content-Disposition: attachment; filename*=UTF-8''<percent-encoded filename>` (RFC 6266/5987,
so filenames cannot inject headers); `X-Content-Type-Options: nosniff`.

A document id from another workspace is 404 `not_found` even for a member of both: lookups are
always by `(workspace_id, document_id)`.

## Errors (`domain/errors.py`) and HTTP mapping

| Domain error | HTTP | `code` |
|---|---|---|
| `PayloadTooLargeError` (new) | 413 | `file_too_large` |
| `UnsupportedMediaTypeError` (new) | 415 | `unsupported_file_type` |
| `InvalidInputError` | 422 | `empty_file` |
| `ConflictError` | 409 | `duplicate_document` |
| `NotFoundError` | 404 | `not_found` |

## Logging

Log upload, duplicate and delete events with `workspace_id`, `document_id`, `size_bytes` and
`status`. Never log file content; do not log filenames (user data).

## Tests (test-first)

Unit (no Docker):
- Validation: allowed and rejected extensions (case-insensitive), path stripping, PDF signature,
  UTF-8 / NUL checks, size limit at exactly `MAX_UPLOAD_BYTES` and one byte over, empty file.
- Upload service with the fake storage: stored under the id-based key, SHA-256 and size recorded,
  stored bytes removed on every validation failure.
- `LocalFileStorage` with `tmp_path`: save/open/delete round trip, no partial file after a failing
  stream, missing key on open -> `NotFoundError`, delete of a missing key is silent, a key
  escaping the root is rejected.
- Error mapping for 413 and 415.

DB-backed (`@pytest.mark.db`), API level, with the fake storage injected:
- Upload returns 202 `pending` with the right metadata; duplicate -> 409; same bytes in another
  workspace is allowed.
- Content-Length guard: oversize header -> 413 without reading the body.
- List: newest first, status filter, pagination and `total`.
- Get, download (headers and bytes), delete (row gone, file deleted).
- Deleting a workspace cascades its documents (rows).
- Cross-tenant: a user of workspace A gets 404 for list, get, download and delete in workspace B,
  and for B's document ids used under A's URL; uploading into B -> 404 and nothing is stored.

## Out of scope for Phase 2

Enqueueing or running ingestion (Phase 3), S3/MinIO storage, renaming documents, DOCX or other
types, virus scanning, per-workspace quotas, orphan-file cleanup, resumable or chunked uploads,
upload rate limiting (Phase 7).

## Definition of done

- Every endpoint above implemented and tested, including the cross-tenant tests.
- Full check passes (`ruff`, `lint-imports`, `mypy app/`, `pytest -q` with Docker up).
- Migration `0004` reviewed by a human; `alembic upgrade head` and `downgrade base` run cleanly.
- `docker compose up -d --build web` stores uploads on the `storage` volume.
