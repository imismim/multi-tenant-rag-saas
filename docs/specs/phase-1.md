# Phase 1 spec: auth and workspaces

Goal: users register, log in, create workspaces and manage members. A user of workspace A
gets 404 on anything in workspace B.

Branches (both from `develop`, merged in this order):
1. `feature/auth`: users, password hashing, tokens, auth endpoints.
2. `feature/workspaces`: workspaces, memberships, roles, permission dependency.

## Decisions (from the spec interview, 2026-12-18)

| Topic | Decision |
|---|---|
| Password hashing | Argon2id |
| Access token | JWT, 30 minutes |
| Refresh token | Opaque random string, 30 days, stored in Redis, rotated on every use |
| Token delivery | JSON body (no cookies) |
| Refresh token reuse | Revoke the whole token family |
| Primary keys | UUID v4 |
| Roles | `owner`, `admin`, `member` |
| Adding members | By email of an already registered user; joins immediately |
| Non-member access | 404 (403 only for a member lacking the role) |
| Owners | One or more; the last owner cannot leave, be removed or be demoted |
| Workspace delete | Hard delete with cascade |
| Registration | Email + password + name |

## New dependencies

- `argon2-cffi`: Argon2id hashing (no stdlib equivalent).
- `PyJWT`: sign and verify access tokens (maintained; `python-jose` is not).
- `redis` (redis-py, asyncio API): refresh token storage.
- `email-validator` (via `pydantic[email]`): `EmailStr` validation.

## Config (`core/config.py`, listed in `.env.example`)

| Variable | Default | Notes |
|---|---|---|
| `JWT_SECRET` | none, required | At least 32 characters; validated at startup |
| `JWT_ALGORITHM` | `HS256` | |
| `ACCESS_TOKEN_TTL_MINUTES` | `30` | |
| `REFRESH_TOKEN_TTL_DAYS` | `30` | |
| `REDIS_URL` | none, required | e.g. `redis://localhost:6379/0` |
| `PASSWORD_MIN_LENGTH` | `12` | |

## Data model (one Alembic migration per branch)

`users` (global, not tenant data)
- `id` UUID PK, `email` text, `name` text (1-100 chars), `password_hash` text,
  `created_at` timestamptz default now().
- Unique index on `lower(email)`. Emails are stored lowercased and stripped.

`workspaces`
- `id` UUID PK, `name` text (1-100 chars), `created_at` timestamptz.

`memberships` (tenant data)
- `workspace_id` UUID FK -> `workspaces.id` ON DELETE CASCADE,
  `user_id` UUID FK -> `users.id` ON DELETE CASCADE,
  `role` Postgres enum `workspace_role` (`owner`, `admin`, `member`), `created_at` timestamptz.
- PK (`workspace_id`, `user_id`); index on `user_id` (the PK covers `workspace_id`).

Domain: `User`, `Workspace`, `Membership` entities and the `WorkspaceRole` enum live in
`domain/`; repositories map ORM rows to them.

## Tokens

Access token (JWT): claims `sub` (user id), `iat`, `exp`, `type="access"`. Verified on every
protected request; wrong signature, expired, or wrong `type` -> 401. No DB lookup besides
loading the user for `/auth/me`.

Refresh token: `secrets.token_urlsafe(32)`. Only its SHA-256 hash is stored. Redis keys:
- `refresh:<hash>` -> `{user_id, family_id}`, TTL = refresh TTL.
- `refresh_family:<family_id>` -> set of active hashes, TTL = refresh TTL.
- `refresh_used:<hash>` -> `family_id`, kept for the refresh TTL after rotation.

Flows:
- Login creates a new family and returns an access + refresh pair.
- Refresh: if `refresh:<hash>` exists, delete it, mark it used, issue a new pair in the same
  family. If the hash is in `refresh_used:`, revoke the whole family and return 401.
  Unknown hash -> 401.
- Logout revokes the family of the given refresh token; always 204 (no token oracle).

Redis access sits behind a `RefreshTokenStore` Protocol in `domain/ports.py`
(test seam: unit tests use an in-memory fake). Concrete adapter in `adapters/`.

## Endpoints

All request/response bodies are Pydantic schemas in `api/schemas/`. Errors use one body shape:
`{"error": {"code": "<snake_case>", "message": "<text>"}}`.

### Auth (`feature/auth`)

| Method and path | Auth | Success | Errors |
|---|---|---|---|
| `POST /auth/register` `{email, password, name}` | none | 201 `{id, email, name, created_at}` | 409 email taken, 422 invalid |
| `POST /auth/login` `{email, password}` | none | 200 `{access_token, refresh_token, token_type: "bearer", expires_in}` | 401 |
| `POST /auth/refresh` `{refresh_token}` | none | 200 new token pair | 401 |
| `POST /auth/logout` `{refresh_token}` | none | 204 | none |
| `GET /auth/me` | bearer | 200 user | 401 |

Login returns the same 401 message for unknown email and wrong password, and verifies against a
dummy hash when the email is unknown so response time does not reveal registered emails.

### Workspaces (`feature/workspaces`)

| Method and path | Minimum role | Success |
|---|---|---|
| `POST /workspaces` `{name}` | any user | 201 workspace; creator becomes `owner` |
| `GET /workspaces` | any user | 200 list of the caller's workspaces with the caller's role |
| `GET /workspaces/{id}` | member | 200 workspace with the caller's role |
| `PATCH /workspaces/{id}` `{name}` | owner | 200 workspace |
| `DELETE /workspaces/{id}` | owner | 204 |
| `GET /workspaces/{id}/members` | member | 200 list `{user_id, email, name, role, created_at}` |
| `POST /workspaces/{id}/members` `{email, role}` | admin | 201 membership |
| `PATCH /workspaces/{id}/members/{user_id}` `{role}` | admin | 200 membership |
| `DELETE /workspaces/{id}/members/{user_id}` | admin, or self | 204 |

Not a member of `{id}` (or `{id}` does not exist) -> 404 for every route above.

Role rules (enforced in services, not routers):
- Only an owner may grant, change or revoke the `owner` role, or act on an owner's membership.
- Admins may add, remove, and switch members between `member` and `admin`.
- Any member may remove themselves (leave).
- The last owner cannot leave, be removed or be demoted -> 409 `last_owner`.
- Adding: unknown email -> 404 `user_not_found`; already a member -> 409 `already_member`.

Membership is checked by a FastAPI dependency (`require_role(min_role)`) in `api/` that calls a
service; the service raises domain errors, the dependency never queries the DB itself.

## Errors (`domain/errors.py`) and HTTP mapping (one handler module in `api/`)

| Domain error | HTTP | `code` |
|---|---|---|
| `AuthenticationError` | 401 | `invalid_credentials` / `invalid_token` |
| `NotFoundError` | 404 | `not_found`, `user_not_found` |
| `PermissionDeniedError` | 403 | `forbidden` |
| `ConflictError` | 409 | `email_taken`, `already_member`, `last_owner` |

## Tests (test-first)

Unit (no Docker): password hashing, JWT encode/decode/expiry, refresh rotation and family
revocation with the fake store, role rules in the membership service (incl. every last-owner
case), error-to-HTTP mapping.

DB-backed, marked `@pytest.mark.db` (Postgres test DB with per-test rollback; the Redis adapter
gets one integration test against docker Redis):
- Register, duplicate email (case-insensitive), login, refresh, reuse detection, logout, `/me`.
- Workspace CRUD and member management for each role.
- Cross-tenant: a user in workspace A gets 404 for `GET`, `PATCH`, `DELETE` of B, for B's
  member list, and for adding, changing or removing members in B; `GET /workspaces` never
  lists B.

## Out of scope for Phase 1

Email verification, password reset, invite tokens or emails to unregistered users, login rate
limiting (Phase 7), soft delete, audit log, ownership transfer as a separate action.

## Definition of done

- Every endpoint above implemented and tested, including the cross-tenant tests.
- Full check passes (`ruff`, `lint-imports`, `mypy app/`, `pytest -q` with Docker up).
- Migrations reviewed by a human; `alembic upgrade head` and `downgrade base` both run cleanly.
