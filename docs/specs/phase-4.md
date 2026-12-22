# Phase 4 spec: hybrid retrieval

Goal: a workspace member sends a question and gets back the most relevant chunks of that
workspace's documents, ranked, with scores and sources (document, page, chunk), so that Phase 5 can
answer with citations.

Branch: `feature/hybrid-retrieval` (from `develop`).

Answer generation, chat history and citations in prose are Phase 5. Retrieval evals are Phase 6;
this phase fixes the parameters below as defaults in config so Phase 6 can measure and tune them.

## Decisions (from the spec interview, 2026-12-22)

| Topic | Decision |
|---|---|
| Retrievers | pgvector cosine distance (HNSW) and PostgreSQL full-text search (`simple`, GIN), both filtered by `workspace_id` before ranking |
| Fusion | Reciprocal Rank Fusion, `k = 60` |
| Candidates | 40 per retriever |
| Reranker | Voyage `rerank-2.5-lite`, on by default, behind the `Reranker` port; `RERANK_ENABLED=false` turns it off |
| Endpoint | `POST /workspaces/{id}/search`, JSON body `{query, top_k}`; any member |
| Results | `top_k` default 8, at most 50 |
| Filters | None besides the workspace: every chunk of the workspace is searchable |
| Query embedding | `Embedder.embed_query`, Voyage `input_type="query"`, same model and dimension as documents |

## Config (`core/config.py`, listed in `.env.example`)

| Variable | Default | Notes |
|---|---|---|
| `SEARCH_CANDIDATES_PER_RETRIEVER` | `40` | Rows each retriever returns before fusion; 1-200 |
| `SEARCH_RRF_K` | `60` | RRF constant; > 0 |
| `SEARCH_DEFAULT_TOP_K` | `8` | Results when the request gives no `top_k`; must not exceed the maximum |
| `SEARCH_MAX_TOP_K` | `50` | Largest `top_k` a request may ask for |
| `SEARCH_MAX_QUERY_CHARS` | `2000` | Longer queries are rejected with 422 |
| `SEARCH_HNSW_EF_SEARCH` | `100` | `hnsw.ef_search` for the vector query; >= candidates per retriever |
| `RERANK_ENABLED` | `true` | |
| `RERANK_MODEL` | `rerank-2.5-lite` | |
| `RERANK_TIMEOUT_SECONDS` | `10` | Per HTTP request |

The web app now needs `VOYAGE_API_KEY` and `VOYAGE_BASE_URL` too (query embeddings and reranking):
compose passes them to `web` as it does to `worker`. Without a key the app still starts and every
other endpoint works; search answers 503 `search_unavailable`.

## Ports and adapters

`domain/ports.py`:

```python
class Embedder(Protocol):
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]: ...
```

- `embed_query`: one request with `input_type="query"`; same error classes as `embed_documents`.
- `Reranker.rerank` returns one relevance score per text, in the order of `texts` (higher is
  better). It is one of the four ports named in CLAUDE.md.
- `VoyageReranker(client: httpx.AsyncClient, ...)` in `adapters/`: `POST {base_url}/rerank` with
  `query`, `documents`, `model`, `truncation: true` and no `top_k`; maps `data[].index` back to
  input order and checks that every input got exactly one finite score. Error classes as in
  `VoyageEmbedder` (temporary: 429, 5xx, timeouts, connection errors; permanent: 401/403, other
  4xx, malformed responses). Check the request schema against Voyage's API reference during
  implementation.
- The web app keeps one `httpx.AsyncClient` in `AppResources` (one event loop per process),
  closed on shutdown.
- Tests: `httpx.MockTransport`, no network.

## Retrieval (repository and pure fusion)

`ChunkRepository` gains two read methods; both take `workspace_id` and filter by it before ranking:

- `vector_search(workspace_id, embedding, limit) -> list[ChunkHit]`: `ORDER BY embedding <=>
  :query LIMIT :limit`, inside a transaction that sets `SET LOCAL hnsw.iterative_scan =
  strict_order` and `SET LOCAL hnsw.ef_search = SEARCH_HNSW_EF_SEARCH`. Without iterative scans
  the HNSW index returns the nearest `ef_search` rows of *all* tenants and the workspace filter
  can leave a small workspace with few or no results (pgvector 0.8.3 is installed).
- `text_search(workspace_id, query, limit) -> list[ChunkHit]`: `tsv @@
  websearch_to_tsquery('simple', :query)`, ordered by `ts_rank_cd` descending. A query with no
  searchable terms (only punctuation) returns no rows; it is not an error.
- `ChunkHit`: chunk id, document id, document filename, ordinal, page, text, and the retriever's
  raw score (cosine similarity `1 - distance`, or `ts_rank_cd`). Joined with `documents` on the
  composite key, so the filename comes from the same workspace.
- Ties are broken by chunk id, so results are deterministic.

`domain/fusion.py` (pure): `reciprocal_rank_fusion(rankings, k) -> list[FusedHit]` where each
chunk's score is the sum over the rankings it appears in of `1 / (k + rank)`, rank from 1. Ties
are broken by chunk id.

## Search flow (`SearchService.search(actor, query, top_k)`)

1. Validate: query stripped, 1 to `SEARCH_MAX_QUERY_CHARS` characters; `1 <= top_k <=
   SEARCH_MAX_TOP_K`.
2. Embed the query (`embed_query`).
3. Run both retrievers (sequentially is fine: same session) with `SEARCH_CANDIDATES_PER_RETRIEVER`.
4. Fuse with RRF.
5. If reranking is enabled and there are candidates: rerank every fused candidate (at most twice
   the per-retriever limit) and order by the rerank score, ties broken by RRF order.
   A `TemporaryFailureError` from the reranker falls back to the RRF order, logged as a warning;
   the response says `reranked: false`. A permanent failure is logged as an error and also falls
   back.
6. Return the first `top_k`.

Errors: an embedding failure (temporary or permanent) is 503 `search_unavailable` with the message
"Search is temporarily unavailable."; the details are logged, never returned.
An empty workspace returns 200 with no results.

## API

`POST /workspaces/{id}/search`: `require_role(member)`.

Request: `{"query": "...", "top_k": 8}` (`top_k` optional).

Response 200:

```json
{
  "query": "...",
  "reranked": true,
  "results": [
    {
      "rank": 1,
      "score": 0.91,
      "rrf_score": 0.032,
      "rerank_score": 0.91,
      "document_id": "...",
      "filename": "report.pdf",
      "page": 3,
      "chunk_id": "...",
      "ordinal": 7,
      "text": "..."
    }
  ]
}
```

`score` is `rerank_score` when reranked, else `rrf_score`. Errors: 422 `validation_error`
(empty or too long query, `top_k` out of range), 404 `not_found` (non-member), 503
`search_unavailable`.

## Logging

Log each search with `workspace_id`, `top_k`, candidate counts per retriever, `reranked` and
`duration_ms`. Never log the query text, chunk text, filenames or API keys.

## Tests (test-first)

Unit (no Docker):
- RRF: sums over rankings, `k` is applied, a chunk in only one ranking, ties broken by chunk id,
  empty inputs.
- `VoyageEmbedder.embed_query` and `VoyageReranker` with `httpx.MockTransport`: request shape and
  auth header, order mapping, each error class.
- `SearchService` with fakes: validation, the flow above, reranker on and off, reranker failure
  falls back to RRF, embedding failure is `search_unavailable`, logs carry no query text.
- Config: default top_k <= maximum, ef_search >= candidates.

DB-backed (`@pytest.mark.db`):
- `vector_search` and `text_search`: rank order, limit, workspace filter, the `simple`
  configuration with Ukrainian and English text, a punctuation-only query returns nothing.
- A small workspace still gets `limit` vector results when another workspace holds many more
  chunks (iterative scans).
- Search endpoint end to end with a fake embedder and reranker: ranked results with sources,
  `top_k` bounds, empty workspace, 503 on embedding failure, a plain member may search.
- Cross-tenant: searching workspace B as a member of A is 404; a query matching only B's chunks,
  run in A, returns none of them.

## Out of scope for Phase 4

Answer generation and citations in prose (Phase 5); retrieval evals and parameter tuning
(Phase 6); per-document or status filters; pagination of results; query caching; rate limiting;
search over failed or pending documents (they have no chunks); highlighting matched terms.

## Definition of done

- `POST /workspaces/{id}/search` returns ranked chunks with scores and sources (PLAN.md).
- The tenant filter is proven by repository and API tests.
- Full check passes (`ruff`, `lint-imports`, `mypy app/`, `pytest -q` with Docker up).
- With `VOYAGE_API_KEY` set, a search through `docker compose up -d --build web worker` returns
  relevant chunks from a real indexed upload, reranked.
