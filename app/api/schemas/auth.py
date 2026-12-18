import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, EmailStr, Field, StringConstraints


def _strip(value: object) -> object:
    return value.strip() if isinstance(value, str) else value


Email = Annotated[EmailStr, BeforeValidator(_strip)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
# Minimum length is a config value, enforced by the service; the cap only bounds input size.
Password = Annotated[str, Field(min_length=1, max_length=1024)]


class RegisterRequest(BaseModel):
    email: Email
    password: Password
    name: Name


class LoginRequest(BaseModel):
    # A plain string: a malformed email gets the same 401 as any wrong credential.
    email: Annotated[str, Field(max_length=320)]
    password: Password


class RefreshTokenRequest(BaseModel):
    refresh_token: Annotated[str, Field(min_length=1, max_length=256)]


class TokenPairResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class UserResponse(BaseModel):
    id: uuid.UUID
    email: str
    name: str
    created_at: datetime
