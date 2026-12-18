import uuid
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.dependencies import AppResources, get_refresh_token_store
from app.core.security import PasswordHasher
from app.main import create_app
from tests.fakes import FakeRefreshTokenStore

pytestmark = pytest.mark.db

PASSWORD = "correct horse battery staple"


class SpyPasswordHasher(PasswordHasher):
    def __init__(self) -> None:
        super().__init__()
        self.dummy_verifications = 0

    def verify_dummy(self, password: str) -> bool:
        self.dummy_verifications += 1
        return super().verify_dummy(password)


@pytest.fixture
def hasher() -> SpyPasswordHasher:
    return SpyPasswordHasher()


@pytest.fixture
def app(
    docker_settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    hasher: SpyPasswordHasher,
) -> FastAPI:
    app = create_app(docker_settings)
    resources: AppResources = app.state.resources
    app.state.resources = replace(
        resources, session_factory=session_factory, password_hasher=hasher
    )
    store = FakeRefreshTokenStore()
    app.dependency_overrides[get_refresh_token_store] = lambda: store
    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def register(
    client: AsyncClient, email: str = "ada@example.com", name: str = "Ada Lovelace"
) -> Response:
    return await client.post(
        "/auth/register", json={"email": email, "password": PASSWORD, "name": name}
    )


async def login(client: AsyncClient, email: str = "ada@example.com") -> dict[str, str]:
    response = await client.post("/auth/login", json={"email": email, "password": PASSWORD})
    assert response.status_code == 200, response.text
    tokens: dict[str, str] = response.json()
    return tokens


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def assert_error(response: Response, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


# --- Register ---


async def test_register_returns_the_new_user(client: AsyncClient) -> None:
    response = await register(client, email="  Ada@Example.COM ", name=" Ada Lovelace ")

    assert response.status_code == 201
    body = response.json()
    assert set(body) == {"id", "email", "name", "created_at"}
    assert body["email"] == "ada@example.com"
    assert body["name"] == "Ada Lovelace"


async def test_register_duplicate_email_is_case_insensitive(client: AsyncClient) -> None:
    await register(client, email="ada@example.com")

    response = await register(client, email="ADA@example.com")

    assert_error(response, 409, "email_taken")


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"email": "not-an-email", "password": PASSWORD, "name": "Ada"}, id="email"),
        pytest.param({"email": "a@example.com", "password": "x" * 11, "name": "Ada"}, id="short"),
        pytest.param({"email": "a@example.com", "password": PASSWORD, "name": "  "}, id="blank"),
        pytest.param(
            {"email": "a@example.com", "password": PASSWORD, "name": "n" * 101}, id="long"
        ),
        pytest.param({"email": "a@example.com", "password": PASSWORD}, id="missing-name"),
    ],
)
async def test_register_rejects_invalid_input(client: AsyncClient, payload: dict[str, str]) -> None:
    response = await client.post("/auth/register", json=payload)

    assert_error(response, 422, "validation_error")


async def test_register_error_never_echoes_the_password(client: AsyncClient) -> None:
    response = await client.post(
        "/auth/register",
        json={"email": "not-an-email", "password": "secret-value-123", "name": "Ada"},
    )

    assert "secret-value-123" not in response.text


# --- Login ---


async def test_login_returns_a_token_pair(client: AsyncClient) -> None:
    await register(client)

    response = await client.post(
        "/auth/login", json={"email": "ADA@example.com", "password": PASSWORD}
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"access_token", "refresh_token", "token_type", "expires_in"}
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 30 * 60


async def test_login_wrong_password_and_unknown_email_look_the_same(
    client: AsyncClient, hasher: SpyPasswordHasher
) -> None:
    await register(client)

    wrong_password = await client.post(
        "/auth/login", json={"email": "ada@example.com", "password": "wrong password!!"}
    )
    unknown_email = await client.post(
        "/auth/login", json={"email": "nobody@example.com", "password": PASSWORD}
    )

    assert_error(wrong_password, 401, "invalid_credentials")
    assert unknown_email.status_code == wrong_password.status_code
    assert unknown_email.json() == wrong_password.json()
    # Unknown email still pays for one Argon2 verification (timing).
    assert hasher.dummy_verifications == 1


# --- Refresh ---


async def test_refresh_returns_a_new_pair(client: AsyncClient) -> None:
    await register(client)
    tokens = await login(client)

    response = await client.post("/auth/refresh", json={"refresh_token": tokens["refresh_token"]})

    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["refresh_token"] != tokens["refresh_token"]
    me = await client.get("/auth/me", headers=bearer(body["access_token"]))
    assert me.status_code == 200


async def test_refresh_reuse_revokes_the_family(client: AsyncClient) -> None:
    await register(client)
    stolen = (await login(client))["refresh_token"]
    rotated = await client.post("/auth/refresh", json={"refresh_token": stolen})
    latest = rotated.json()["refresh_token"]

    reuse = await client.post("/auth/refresh", json={"refresh_token": stolen})
    after_reuse = await client.post("/auth/refresh", json={"refresh_token": latest})

    assert_error(reuse, 401, "invalid_token")
    assert_error(after_reuse, 401, "invalid_token")


async def test_refresh_with_unknown_token_is_rejected(client: AsyncClient) -> None:
    response = await client.post("/auth/refresh", json={"refresh_token": "never-issued"})

    assert_error(response, 401, "invalid_token")


# --- Logout ---


async def test_logout_revokes_the_refresh_token(client: AsyncClient) -> None:
    await register(client)
    tokens = await login(client)

    response = await client.post("/auth/logout", json={"refresh_token": tokens["refresh_token"]})
    refresh = await client.post("/auth/refresh", json={"refresh_token": tokens["refresh_token"]})

    assert response.status_code == 204
    assert response.content == b""
    assert_error(refresh, 401, "invalid_token")


async def test_logout_with_unknown_token_is_still_204(client: AsyncClient) -> None:
    response = await client.post("/auth/logout", json={"refresh_token": "never-issued"})

    assert response.status_code == 204


# --- Me ---


async def test_me_returns_the_current_user(client: AsyncClient) -> None:
    registered = (await register(client)).json()
    tokens = await login(client)

    response = await client.get("/auth/me", headers=bearer(tokens["access_token"]))

    assert response.status_code == 200
    assert response.json() == registered


async def test_me_without_a_token_is_401(client: AsyncClient) -> None:
    response = await client.get("/auth/me")

    assert_error(response, 401, "invalid_token")
    assert response.headers["www-authenticate"] == "Bearer"


async def test_me_with_a_refresh_token_as_bearer_is_401(client: AsyncClient) -> None:
    await register(client)
    tokens = await login(client)

    response = await client.get("/auth/me", headers=bearer(tokens["refresh_token"]))

    assert_error(response, 401, "invalid_token")


async def test_me_with_an_expired_token_is_401(client: AsyncClient, app: FastAPI) -> None:
    user_id = (await register(client)).json()["id"]
    resources: AppResources = app.state.resources
    issued_long_ago = datetime.now(UTC) - timedelta(minutes=31)
    expired = resources.access_tokens.issue(uuid.UUID(user_id), now=issued_long_ago)

    response = await client.get("/auth/me", headers=bearer(expired))

    assert_error(response, 401, "invalid_token")
