# Phase 3 spec: ingestion pipeline

Goal: after upload, a background worker parses the file, splits it into chunks, embeds them and
stores them, moving the document `pending -> processing -> ready` (or `failed` with a message).
A member can re-run indexing for a document.

Branch: `feature/ingestion-pipeline` (from `develop`).

Retrieval, query embedding and search endpoints are Phase 4. This phase stores everything Phase 4
needs (vectors, a full-text column and indexes) but adds no query code.

## Decisions (from the spec interview, 2026-12-21)

| Topic | Decision |
|---|---|
| Embedder | Voyage AI `voyage-4`, 1024 dimensions, `input_type="document"`; behind the `Embedder` port |
| Voyage client | `httpx` directly (moves from dev to runtime deps); no `voyageai` package |
| Languages | Mixed, including Ukrainian: full-text config `simple`, multilingual embedder |
| PDF parsing | `pypdf`, text per page; no OCR |
| Scanned / textless PDF | `failed`: "The PDF has no extractable text (it may be a scanned image)." |
| Chunking | Characters, recursive; size 1200, overlap 200 (config); PDF chunks never cross pages |
| Size cap | `MAX_CHUNKS_PER_DOCUMENT` = 2000; over the cap -> `failed`, nothing embedded |
| Failures | Transient -> retry with exponential backoff and jitter, 5 attempts in total, then `failed`. Permanent -> `failed` at once |
| Enqueue | After the upload commits (transaction hook); a broker failure is logged and the document stays `pending` |
| Recovery | `POST .../documents/{doc_id}/reindex`: any member; any status except `processing` |
| Full-text column | Added now: generated `tsvector` (`simple`) with a GIN index; queried from Phase 4 |
| Document fields | `chunk_count` and `indexed_at`, set when a document becomes `ready`, null otherwise |

## New dependencies

- `celery`: task queue (RabbitMQ broker through kombu, which Celery includes). No result backend.
- `pypdf`: PDF text extraction (pure Python, BSD).
- `httpx`: already a dev dependency; becomes a runtime dependency for the Voyage adapter.

## Config (`core/config.py`, listed in `.env.example`)

| Variable | Default | Notes |
|---|---|---|
| `CELERY_BROKER_URL` | none (required) | `amqp://user:pass@host:5672//`; compose builds it from the `RABBITMQ_*` values |
| `VOYAGE_API_KEY` | none | `SecretStr`, optional for the web app; the worker refuses to start without it |
| `VOYAGE_BASE_URL` | `https://ai.mongodb.com/v1` | Atlas Embedding and Reranking API |
| `EMBEDDING_MODEL` | `voyage-4` | |
| `EMBEDDING_DIMENSION` | `1024` | Must equal the `vector(1024)` column; a test checks the model column against this default. Changing it needs a migration |
| `EMBEDDING_BATCH_SIZE` | `128` | Texts per request; check it against Voyage's per-request limits during implementation |
| `EMBEDDING_TIMEOUT_SECONDS` | `30` | Per HTTP request |
| `CHUNK_SIZE_CHARS` | `1200` | |
| `CHUNK_OVERLAP_CHARS` | `200` | Must be smaller than the chunk size (validated) |
| `MAX_CHUNKS_PER_DOCUMENT` | `2000` | |
| `INDEXING_MAX_ATTEMPTS` | `5` | Including the first run |
| `INDEXING_RETRY_BACKOFF_MAX_SECONDS` | `600` | Backoff: 2^attempt seconds with full jitter, capped here |
| `INDEXING_TIME_LIMIT_SECONDS` | `900` | Celery soft time limit per run; the hard limit is 60 s more |
| `WORKER_CONCURRENCY` | `2` | Compose only |

## Data model (one Alembic migration: `0005`, pgvector and tsvector indexes written by hand)

`documents` (changes)
- `chunk_count` integer, nullable, `>= 0`
- `indexed_at` timestamptz, nullable
- unique `(workspace_id, id)`: target of the composite foreign key below

`chunks` (tenant data)
- `id` UUID PK
- `workspace_id` UUID, not null; FK -> `workspaces.id` ON DELETE CASCADE
- `document_id` UUID, not null; composite FK `(workspace_id, document_id)` ->
  `documents (workspace_id, id)` ON DELETE CASCADE, so a chunk can never point at a document of
  another workspace
- `ordinal` integer `>= 0`: position in the document; unique `(document_id, ordinal)`
- `page` integer, nullable, `>= 1`: 1-based PDF page; null for `.txt` / `.md`
- `text` text, not empty
- `embedding` `vector(1024)`, not null
- `tsv` tsvector GENERATED ALWAYS AS (`to_tsvector('simple', text)`) STORED
- `created_at` timestamptz default now()

Indexes:
- `(workspace_id, document_id)`: FK and replace-by-document; leads with `workspace_id` for
  tenant-filtered queries.
- the unique `(document_id, ordinal)`.
- HNSW on `embedding vector_cosine_ops` (Voyage vectors are normalized).
- GIN on `tsv`.

Domain: `Chunk` entity (no embedding) and a `NewChunk` value (ordinal, page, text, embedding);
`Document` gains `chunk_count` and `indexed_at`. Every repository method takes `workspace_id`.

## Ports and adapters

`domain/ports.py`:

```python
class Embedder(Protocol):
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


class IndexingQueue(Protocol):
    async def enqueue(self, workspace_id: uuid.UUID, document_id: uuid.UUID) -> None: ...
```

- `Embedder` is one of the four ports named in CLAUDE.md. Query embedding (`input_type="query"`)
  is added in Phase 4, not now.
- `IndexingQueue` is a test seam: services enqueue without a broker in tests.
- `VoyageEmbedder(client: httpx.AsyncClient, ...)` in `adapters/`: posts batches of
  `EMBEDDING_BATCH_SIZE` to `{base_url}/embeddings` with `model`, `input_type: "document"`,
  `output_dimension`; returns vectors in input order (sorted by `index`); checks each vector's
  length. Error classes:
  - 429, 5xx, timeouts, connection errors -> `TemporaryFailure`
  - 401 / 403 -> permanent: "The embedding service rejected the API key."
  - other 4xx, or a wrong vector length -> permanent: "The embedding service rejected the request."
  The API key is never logged.
- `CeleryIndexingQueue(broker_url)` in `adapters/`: publishes the task **by name**
  (`index_document`) with a Celery client of its own, so adapters do not import `app.workers`.
  Publishing is blocking, so it runs in `asyncio.to_thread` with a short bounded retry policy
  (about 1 s in total), so a broker outage cannot hang the request.
- Tests: `httpx.MockTransport` for Voyage; kombu's in-memory transport (`memory://`) for the
  queue adapter. No network, no Docker.

## Parsing and chunking (pure, in `domain/`)

- `.pdf`: `pypdf` text per page; NUL bytes removed. An encrypted or unreadable PDF -> permanent
  "The file could not be read as a PDF." All pages empty -> the scanned-PDF message above.
- `.txt` / `.md`: UTF-8 (already validated at upload), one "page" with `page = null`.
- Normalization: `\r\n` -> `\n`, runs of more than two newlines collapsed, ends stripped. A
  document with no text left -> permanent "The document contains no text."
- Chunker: recursive on `"\n\n"`, `"\n"`, sentence ends (`. `, `! `, `? `), `" "`, then hard
  splits; chunks of at most `CHUNK_SIZE_CHARS` with `CHUNK_OVERLAP_CHARS` overlap; whitespace-only
  chunks dropped; ordinals are consecutive over the whole document; PDF chunks never cross a
  page boundary. Markdown has no special handling.
- Over `MAX_CHUNKS_PER_DOCUMENT` -> permanent, checked **before** any embedding call:
  "The document is too large to index: {n} chunks, the limit is {max}."

## Indexing flow (`IndexingService.index(workspace_id, document_id)`)

The Celery task receives ids only and loads fresh data. Each step is a short transaction; no
transaction is open while parsing or calling Voyage.

1. **Claim**: lock the document row by `(workspace_id, id)`. Missing (deleted, or ids from
   different workspaces) -> log and return. Otherwise set `processing`, commit. A `processing`
   document is claimed again: it may be a redelivery after a worker crash (`acks_late`).
2. **Parse and chunk** the stored file (`FileStorage.open`); a missing file is permanent:
   "The stored file is missing."
3. **Embed** in batches.
4. **Write**: lock the document row again; if it was deleted meanwhile, discard and return.
   Delete the document's chunks, insert the new ones, set `ready`, `chunk_count`, `indexed_at`,
   clear `error_message`, all in **one transaction**. Re-running replaces chunks and never
   duplicates them.
5. **Permanent failure**: set `failed` with its message (if the document still exists); earlier
   chunks of a re-indexed document are deleted in the same transaction, so `failed` never has
   chunks. Logged; the task ends normally (the message is acked; nothing to retry).
6. **Transient failure** (`TemporaryFailure`, DB connection errors): the task retries with
   backoff; after `INDEXING_MAX_ATTEMPTS` the document becomes `failed`: "Indexing failed after
   {n} attempts: the embedding service or database was unavailable." and the error is re-raised.
7. **Unexpected exception**: `failed` with "Indexing failed because of an internal error.",
   logged with the traceback, re-raised; not retried.
8. **Soft time limit exceeded**: `failed`: "Indexing took longer than {n} seconds."

`error_message` never contains document text, filenames or secrets.

## Celery

- `app/workers/celery_app.py`: broker `CELERY_BROKER_URL`; `task_acks_late=True`,
  `task_reject_on_worker_lost=True`, `worker_prefetch_multiplier=1`, `task_ignore_result=True`,
  JSON serializer; one queue `indexing`.
- `app/workers/tasks.py`: `index_document(workspace_id: str, document_id: str)` is thin: it runs
  the service (async, via `asyncio.run`) with resources built in `core/` and handles only the
  Celery-specific retry and time-limit mechanics.
- Worker resources (engine, storage, Voyage client) are built once per worker process; the
  engine uses no pool shared across event loops.

## Upload and reindex

- Upload (Phase 2 flow) now also registers an after-commit hook that enqueues the document.
  If enqueueing fails: logged (`workspace_id`, `document_id`), the response is still 202 and the
  document stays `pending` (recover with reindex).
- `POST /workspaces/{id}/documents/{doc_id}/reindex`: `require_role(member)`.
  - `processing` -> 409 `document_processing`.
  - Otherwise: status `pending`, `error_message` null, enqueue after commit -> 202 with the
    document. A `ready` document keeps its chunks (still searchable) until the new run replaces
    them in one transaction.
  - Unknown, or another workspace's document -> 404 `not_found`.
- Document body gains `chunk_count` and `indexed_at`.

## Docker

- New `worker` service: same image, `celery -A app.workers.celery_app worker -l info -Q indexing
  --concurrency ${WORKER_CONCURRENCY:-2}`, the same env as `web` plus `VOYAGE_API_KEY`, the
  `storage` volume, `depends_on` db, redis and rabbitmq (healthy).
- `web` gets `CELERY_BROKER_URL`.
- CI needs no RabbitMQ: tests use the fake queue and the in-memory transport.

## Logging

Log claim, ready, failed and retry events with `workspace_id`, `document_id`, `attempt`,
`chunk_count`, `duration_ms` and `status`. Never log document text, chunk text, filenames or the
API key.

## Tests (test-first)

Unit (no Docker):
- Parsing: PDF per-page text (fixture PDFs built in tests), encrypted/broken PDF, textless PDF,
  NUL removal, normalization, empty text.
- Chunker: size and overlap bounds, separator order, no page crossing, consecutive ordinals,
  multibyte text, the chunk cap.
- `VoyageEmbedder` with `httpx.MockTransport`: request shape and auth header, batching, order by
  `index`, dimension check, each error class.
- `CeleryIndexingQueue` with `memory://`: message name, queue, kwargs are ids only.
- `IndexingService` with fakes (embedder, storage, queue, repositories): status sequence, nothing
  embedded over the cap, failure messages, deleted-meanwhile paths.
- Task mechanics with fakes: transient error retries with backoff and ends `failed` after the last
  attempt; permanent error does not retry; unexpected error is re-raised.
- Config: overlap < size, `EMBEDDING_DIMENSION` default equals the model's column dimension.

DB-backed (`@pytest.mark.db`):
- Chunk repository: replace-by-document in one transaction, filters by `workspace_id`, composite
  FK rejects a chunk whose workspace differs from its document's, cascades on document and
  workspace delete.
- End to end with fake embedder and storage: upload a PDF -> run the task -> `ready`, chunks with
  pages, `chunk_count`/`indexed_at` set; running it again leaves the same number of chunks; a
  broken file -> `failed` with a message and no chunks.
- Upload enqueues once after commit; a failed upload (duplicate) enqueues nothing; an enqueue
  failure still returns 202 with `pending`.
- Reindex: 202 for pending/ready/failed, 409 while processing, 404 for unknown ids.
- Cross-tenant: reindex in workspace B -> 404 and nothing enqueued; B's document id under A's URL
  -> 404; a task with A's workspace id and B's document id does nothing.

## Out of scope for Phase 3

Search and retrieval endpoints, query embeddings (Phase 4); OCR; DOCX or other types; Markdown
heading-aware chunking; contextualized or multimodal embeddings; a sweeper for documents stuck in
`pending`; a transactional outbox; re-embedding all documents after a model change; progress
percentages; per-workspace quotas.

## Definition of done

- Uploading a PDF ends with `ready` and stored chunks; re-running the task does not duplicate
  chunks; a broken file ends `failed` with a message (PLAN.md).
- Reindex endpoint implemented with cross-tenant tests.
- Full check passes (`ruff`, `lint-imports`, `mypy app/`, `pytest -q` with Docker up).
- Migration `0005` reviewed by a human; `alembic upgrade head` and `downgrade base` run cleanly.
- With `VOYAGE_API_KEY` set in `.env`, `docker compose up -d --build web worker` indexes a real
  upload end to end.
