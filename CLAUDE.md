# Project: multi-tenant RAG platform

FastAPI backend where users create workspaces, upload documents, and ask questions answered
with citations. Documents are indexed asynchronously (Celery); answers use hybrid retrieval
(pgvector + PostgreSQL full-text search) and an LLM.

## Commands
- Install: `pip install -e ".[dev]"`
- Infra (Postgres+pgvector, Redis, RabbitMQ): `docker compose up -d db redis rabbitmq`
- Env: `cp .env.example .env` (all config, including docker compose, comes from `.env`)
- Run API: `uvicorn app.main:create_app --factory --reload` ; in Docker: `docker compose up -d --build web`
- Run worker: `celery -A app.workers.celery_app worker -l info`
- Migrations: `alembic upgrade head` ; new: `alembic revision --autogenerate -m "<msg>"`
- Tests (all): `pytest -q` ; single file: `pytest path/to/test_x.py -q` ; single test: `pytest path/to/test_x.py::test_name -q`
- Lint + format check: `ruff check . && ruff format --check .`
- Types: `mypy app/`
- Layer rules: `lint-imports` (contracts in `pyproject.toml`; never loosen a contract to make it pass)
- Full check (run before declaring any task done): `ruff check . && ruff format --check . && lint-imports && mypy app/ && pytest -q`
- Tests without the DB (used by the Stop hook): `pytest -q -m "not db"`
- Retrieval evals: `python -m evals.run` (exists from Phase 6 on; must not regress, see "Retrieval")

## Architecture (layers, dependencies point downward only)
```
app/
  api/            # FastAPI routers + request/response schemas (Pydantic). No business logic.
  services/       # Business logic / use cases. Orchestrates repositories and ports.
  repositories/   # All SQLAlchemy queries. The only layer that touches the DB session.
  domain/         # Pure Python: entities, enums, errors, Protocols (ports). No framework imports.
  adapters/       # Concrete implementations of ports: LLM client, embedder, reranker, file storage.
  workers/        # Celery app + task definitions. Tasks are thin: call a service, nothing more.
  core/           # config (pydantic-settings), security, logging, dependencies wiring.
  db/             # SQLAlchemy models, session factory, Alembic env.
tests/            # mirrors app/ structure
evals/            # retrieval/answer quality evals with fixtures
```
Rules:
- `api -> services -> repositories -> db`. Never import upward or skip a layer
  (routers must not run SQLAlchemy queries; repositories must not know about HTTP).
- `domain/` imports nothing from the other layers.
- Services depend on Protocols from `domain/ports.py` (LLMClient, Embedder, Reranker, FileStorage),
  never on concrete clients. Concrete adapters are wired in `core/dependencies.py`.
- Constructor injection only; no module-level singletons holding clients or sessions.
- One responsibility per service class; prefer small focused functions over large classes.
- Prefer composition over inheritance. Add an abstraction only when there are two real
  implementations or a test needs a seam; do not add speculative layers.
  The four ports in `domain/ports.py` count as test seams and are allowed with one adapter.

## Stack and conventions
- Python 3.12, FastAPI, async SQLAlchemy 2.0 (`Mapped[...]` / `mapped_column` style), Alembic,
  PostgreSQL + pgvector, Celery + RabbitMQ, Redis, Pydantic v2, pytest + pytest-asyncio.
- Everything on the request path is `async`. Blocking work (parsing, embedding) lives in Celery tasks.
- Full type hints; `mypy --strict` clean for `app/`. No `Any` without a comment explaining why.
- Pydantic schemas live in `api/schemas/`; never return ORM models from routers.
- Errors: raise domain exceptions from `domain/errors.py`; map them to HTTP responses in one
  exception-handler module. Do not raise `HTTPException` outside `api/`.
- Config only through `core/config.py` (pydantic-settings). Never read `os.environ` elsewhere.
- Logging: structured logger from `core/logging.py`; never `print`. Never log document text,
  tokens, or secrets.
- Code, comments, docstrings, commit messages, and all files: English.

## Multi-tenancy (critical)
- Every table holding user data has `workspace_id`. Every repository query on such tables must
  filter by `workspace_id`. Repository methods take `workspace_id` as a required argument.
- Retrieval queries must filter by `workspace_id` before ranking.
- Every new endpoint needs a test proving a user of workspace A cannot read or affect workspace B.

## Ingestion pipeline
- Flow: upload -> store file -> create `documents` row (`pending`) -> enqueue Celery task ->
  parse -> chunk -> embed -> write `chunks` -> mark `ready` (or `failed` with an error message).
- Celery tasks must be idempotent: re-running a task for the same document replaces its chunks
  (delete + insert in one transaction) and never duplicates them.
- Tasks use `acks_late`, bounded retries with backoff, and never swallow exceptions silently.
- Chunking and embedding parameters live in config, not in code.

## Retrieval
- Hybrid search: vector similarity (pgvector, cosine) + PostgreSQL full-text search, merged with
  Reciprocal Rank Fusion, optionally followed by a reranker (behind the `Reranker` port).
- Answers must include citations (document id, page/chunk reference). If retrieved context is
  insufficient, the answer says so instead of guessing.
- Once `evals/` exists (Phase 6), changing chunk size, embedding model, k, or fusion parameters
  requires running evals and recording before/after numbers in the PR description.

## Database
- Schema changes only via Alembic migrations; never edit applied migrations.
- Vector dimension is defined once in config; a model change that alters it needs a migration.
- Add an index with every new foreign key and every filtered column (HNSW for vectors, GIN for tsvector).
- Migrations must be reviewed by a human before merge.

## Testing
- Write a failing test first for bug fixes. New endpoints and services need tests.
- Unit tests use fakes for ports (fake LLM, fake embedder); no network calls in tests.
- DB tests run against the docker-compose Postgres with a dedicated test database; each test is
  isolated by a transaction rollback. Mark them `@pytest.mark.db` (marker registered in
  `pyproject.toml`) so they can be skipped when Docker is not running.
- Do not weaken or delete a test to make it pass; fix the cause or ask.

## Git workflow (Git Flow)
Branches:
- `main`: production-ready, tagged releases only. `develop`: integration branch.
- `feature/<issue>-<short-kebab-description>` branched from `develop`, e.g. `feature/12-hybrid-search`
- `bugfix/<issue>-<short-kebab-description>` branched from `develop`
- `release/<x.y.z>` branched from `develop`, merged into `main` and back into `develop`
- `hotfix/<x.y.z>` branched from `main`, merged into `main` and back into `develop`
- If there is no issue number, omit it: `feature/hybrid-search`.

Commits follow Conventional Commits: `<type>(<scope>): <subject>`
- Types: `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `build`, `ci`, `chore`, `revert`.
- Scopes: `api`, `auth`, `workspaces`, `documents`, `ingestion`, `retrieval`, `chat`, `db`,
  `workers`, `adapters`, `evals`, `infra`, `deps`, `claude` (Claude Code config: `.claude/`, `CLAUDE.md`).
- Omit the scope only for repo-wide changes that fit no scope, e.g. `docs: add project plan`.
- Subject: imperative mood, lowercase, no trailing period, max 72 characters.
  Good: `feat(retrieval): add reciprocal rank fusion`. Bad: `Fixed stuff`.
- Body (optional) explains why, not what. Breaking changes: `!` after scope and a `BREAKING CHANGE:` footer.
- One logical change per commit; do not mix refactoring with behavior changes.
- Reference issues in the footer: `Refs #12` / `Closes #12`.

Rules for Claude:
- Never commit or push unless explicitly asked. When asked to commit, show the proposed message first.
- Never commit directly to `main` or `develop`; work on a `feature/*` or `bugfix/*` branch.
- Never force-push, rewrite published history, or skip hooks (`--no-verify`).
- Before committing, run the full check command; do not commit with failing checks.
- Do not stage `.env`, secrets, or `CLAUDE.local.md`.

## Do not
- Do not read or modify `.env`; use `.env.example` for variable names.
- Do not add dependencies without saying why; prefer the standard library and existing deps.
- Do not use `eval`/`exec` on user input; do not build SQL by string concatenation.
- Do not add features, endpoints, or abstractions beyond what the current task asks for.

## Gotchas
- `pgvector` and `tsvector` indexes are created in migrations by hand (autogenerate misses them);
  check the generated migration before applying.
- Embedding dimension must match the `vector(N)` column; a mismatch fails at insert time.
- Celery tasks receive IDs, not objects; load fresh data inside the task.