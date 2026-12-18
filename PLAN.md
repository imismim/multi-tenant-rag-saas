# Development plan: multi-tenant RAG platform

Target: a portfolio-grade backend in about 4-6 weeks. Each phase ends in a working,
demonstrable state and a merge into `develop`.

Git conventions are defined in `CLAUDE.md` (Git Flow branches + Conventional Commits).
Below, every phase lists its branches and example commits.

## Working agreement per phase
1. Create the branch from `develop`.
2. Ask Claude to interview you and write a short spec for the phase to `docs/specs/<phase>.md`.
3. Start a fresh session, build from the spec in small commits.
4. Run the full check; ask Claude for evidence (command + output).
5. Review the diff against the spec (`/code-review` or "review against the spec, skip style").
6. Open a PR into `develop`; merge when green.

---

## Phase 0: Bootstrap (day 1-2)

Goal: empty but fully wired project with CI and a green check.

Branches / commits:
- `git init`, create `main`, then `develop` from it.
- `feature/project-skeleton`
  - `chore(infra): add pyproject with ruff, mypy and pytest config`
  - `build(infra): add docker compose with postgres pgvector, redis and rabbitmq`
  - `feat(api): add app factory and health endpoint`
  - `test(api): add health endpoint test`
  - `ci(infra): add github actions workflow for lint, types and tests`
  - `docs: add CLAUDE.md and project plan`
- `feature/claude-setup`
  - `chore(claude): add settings with stop hook running lint, types and non-db tests`
  - `chore(claude): add path-scoped rules for api and workers`

Deliverables:
- `app/` layout from CLAUDE.md with empty packages, `core/config.py` (pydantic-settings), `.env.example`.
- `docker-compose.yml`: `db` (pgvector image), `redis`, `rabbitmq`, optional `api`/`worker`.
- Alembic initialised; first migration enables the `vector` extension.
- `pyproject.toml` registers a `db` pytest marker for tests that need Postgres.
- `.github/workflows/ci.yml`: install, ruff, mypy, pytest (all tests, including `db`) with service containers.
- `.claude/settings.json` with a Stop hook (add only after the baseline check is green).
  It skips `db` tests so a stopped Docker cannot block Claude in a loop; the full check
  still runs in CI and before every commit:
  ```json
  {
    "hooks": {
      "Stop": [
        { "hooks": [
          { "type": "command",
            "command": "(ruff check . && ruff format --check . && lint-imports && mypy app/ && pytest -q -m 'not db') 1>&2 || exit 2" }
        ] }
      ]
    }
  }
  ```
- `import-linter` contracts enforcing the layer rules (`lint-imports`), part of the full check.

Definition of done: `docker compose up -d` works, `GET /health` returns 200, CI is green.

---

## Phase 1: Auth and workspaces (week 1)

Goal: users register, log in, create workspaces and invite members.

Branches:
- `feature/auth` and `feature/workspaces`

Example commits:
- `feat(db): add users, workspaces and memberships models`
- `feat(auth): add password hashing and jwt access tokens`
- `feat(auth): add refresh token rotation backed by redis`
- `feat(api): add register, login and refresh endpoints`
- `feat(workspaces): add create and list workspace endpoints`
- `feat(workspaces): add membership roles and permission dependency`
- `test(workspaces): add cross-tenant access tests`

Definition of done: endpoints covered by tests; a user of workspace A gets 403/404 on B's resources.

---

## Phase 2: Documents upload (week 1-2)

Goal: upload a file into a workspace, see its status.

Branch: `feature/document-upload`

Example commits:
- `feat(db): add documents table with status enum`
- `feat(documents): add file storage port and local adapter`
- `feat(documents): add upload endpoint with size and type validation`
- `feat(documents): add list and get document endpoints`
- `test(documents): cover upload validation and tenant isolation`

Definition of done: upload returns `202`-style response with `pending` document; files are stored per workspace.

---

## Phase 3: Ingestion pipeline (week 2)

Goal: background parse -> chunk -> embed -> store, with status updates.

Decide before the spec interview: local sentence-transformers (no API cost, but pulls in
torch and makes CI and Docker images large) or an API embedder behind the same `Embedder` port.
The choice fixes the vector dimension in the first `chunks` migration.

Branches: `feature/ingestion-pipeline`, `feature/embeddings-adapter`

Example commits:
- `feat(workers): add celery app with rabbitmq broker and retry defaults`
- `feat(ingestion): add pdf and text parsers`
- `feat(ingestion): add recursive chunker with configurable size and overlap`
- `feat(adapters): add embedder port and sentence-transformers adapter`
- `feat(db): add chunks table with vector column and hnsw index`
- `feat(ingestion): add idempotent index document task`
- `feat(documents): enqueue indexing on upload and track status`
- `test(ingestion): add idempotency and failure-path tests`

Definition of done: uploading a PDF ends with `ready` status and stored chunks; re-running the task does not duplicate chunks; a broken file ends as `failed` with a message.

---

## Phase 4: Retrieval (week 3)

Goal: relevant chunks for a query, scoped to a workspace.

Branch: `feature/hybrid-retrieval`

Example commits:
- `feat(retrieval): add vector search repository method`
- `feat(db): add tsvector column and gin index for chunks`
- `feat(retrieval): add full-text search repository method`
- `feat(retrieval): merge results with reciprocal rank fusion`
- `feat(retrieval): add reranker port and optional cross-encoder adapter`
- `feat(api): add search endpoint returning ranked chunks`
- `test(retrieval): add fusion unit tests and tenant filter test`

Definition of done: search endpoint returns ranked chunks with scores and sources; tenant filter proven by tests.

---

## Phase 5: Answer generation with citations (week 3-4)

Goal: chat endpoint that answers from retrieved context and cites sources.

Branch: `feature/chat-answers`

Example commits:
- `feat(adapters): add llm client port and anthropic adapter`
- `feat(chat): add prompt builder with numbered context blocks`
- `feat(chat): add answer service with citation extraction`
- `feat(chat): add insufficient-context fallback`
- `feat(api): add chat endpoint with server-sent events streaming`
- `test(chat): add tests with fake llm and fake retriever`

Definition of done: answers include citations that point to real chunks; off-topic questions return an "insufficient context" answer.

---

## Phase 6: Evaluation (week 4)

Goal: measurable quality and a comparison table for the README.

Branch: `feature/evals`

Example commits:
- `feat(evals): add dataset format and 40 question-answer pairs`
- `feat(evals): add retrieval metrics hit rate and mrr`
- `feat(evals): add runner comparing vector, fts and hybrid strategies`
- `docs(evals): add results table to readme`

Definition of done: `python -m evals.run` prints metrics per strategy; results table is in the README.

---

## Phase 7: Production hardening and polish (week 5-6)

Branches: `feature/caching-rate-limits`, `feature/observability`, `feature/deployment`

Example commits:
- `feat(api): add redis rate limiting per user and workspace`
- `perf(retrieval): cache query embeddings in redis`
- `feat(infra): integrate sentry and request timing logs`
- `feat(chat): record token usage and latency per request`
- `build(infra): add production dockerfile and compose profile`
- `docs: add architecture diagram, setup guide and demo section to readme`

Release:
- `release/0.1.0` from `develop` -> merge into `main`, tag `v0.1.0`, merge back into `develop`.

Definition of done: public demo or screencast, README with architecture diagram, evals table, and quick start.

---

## First prompts for Claude Code

Session 1 (bootstrap):
```
Read CLAUDE.md. Create the Phase 0 skeleton from PLAN.md on branch feature/project-skeleton.
Do not commit; propose commit messages when the full check passes.
```

Spec interview (each phase):
```
I want to implement Phase <N> from PLAN.md. Interview me until you could write the spec,
then write it to docs/specs/phase-<N>.md.
```

Implementation:
```
Implement docs/specs/phase-<N>.md. Work test-first. Run the full check after each step and show
me the command output. Propose one commit message per logical change; do not commit until I say so.
```

Review:
```
Use a subagent to review the diff against docs/specs/phase-<N>.md. Check every requirement is
implemented, tenant isolation is tested, and migrations are correct. Report gaps affecting
correctness; skip style.
```

## Risks to watch
- Tenant leaks: every query filtered by `workspace_id`, tested explicitly.
- Non-idempotent tasks creating duplicate chunks.
- Embedding dimension / model changes without a migration.
- Scope creep: finish Phases 0-5 before adding extras (multi-modal, GraphRAG, agents).