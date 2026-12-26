from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel

from app.api.errors import register_exception_handlers
from app.domain.errors import (
    AuthenticationError,
    ConflictError,
    DomainError,
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    PermissionDeniedError,
    UnsupportedMediaTypeError,
)


class Payload(BaseModel):
    name: str


def make_app() -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)
    errors: dict[str, DomainError] = {
        "auth": AuthenticationError("Bad credentials."),
        "token": AuthenticationError("Bad token.", code="invalid_token"),
        "conflict": ConflictError("Email taken.", code="email_taken"),
        "invalid": InvalidInputError("Password too short."),
        "not_found": NotFoundError("Workspace not found."),
        "user_not_found": NotFoundError("No such user.", code="user_not_found"),
        "forbidden": PermissionDeniedError("Owners only."),
        "too_large": PayloadTooLargeError("File too large."),
        "unsupported": UnsupportedMediaTypeError("Only PDF."),
        "unmapped": DomainError("Something domain-specific."),
    }

    @app.get("/raise/{name}")
    async def raise_error(name: str) -> None:
        raise errors[name]

    @app.post("/validate")
    async def validate(payload: Payload) -> Payload:
        return payload

    return app


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=make_app(), raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.parametrize(
    ("name", "status", "code", "message"),
    [
        ("auth", 401, "invalid_credentials", "Bad credentials."),
        ("token", 401, "invalid_token", "Bad token."),
        ("conflict", 409, "email_taken", "Email taken."),
        ("invalid", 422, "validation_error", "Password too short."),
        ("not_found", 404, "not_found", "Workspace not found."),
        ("user_not_found", 404, "user_not_found", "No such user."),
        ("forbidden", 403, "forbidden", "Owners only."),
        ("too_large", 413, "file_too_large", "File too large."),
        ("unsupported", 415, "unsupported_file_type", "Only PDF."),
    ],
)
async def test_domain_errors_map_to_status_and_body(
    client: AsyncClient, name: str, status: int, code: str, message: str
) -> None:
    response = await client.get(f"/raise/{name}")

    assert response.status_code == status
    assert response.json() == {"error": {"code": code, "message": message}}


async def test_authentication_error_asks_for_a_bearer_token(client: AsyncClient) -> None:
    response = await client.get("/raise/auth")

    assert response.headers["www-authenticate"] == "Bearer"


async def test_unmapped_domain_error_is_a_500_without_details(client: AsyncClient) -> None:
    response = await client.get("/raise/unmapped")

    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal_error", "message": "Internal server error."}
    }


async def test_request_validation_errors_use_the_same_shape(client: AsyncClient) -> None:
    response = await client.post("/validate", json={})

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert "name" in body["error"]["message"]


async def test_unknown_route_uses_the_same_shape(client: AsyncClient) -> None:
    response = await client.get("/no-such-route")

    assert response.status_code == 404
    assert response.json() == {"error": {"code": "not_found", "message": "Not Found"}}


async def test_wrong_method_uses_the_same_shape(client: AsyncClient) -> None:
    response = await client.delete("/validate")

    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"
