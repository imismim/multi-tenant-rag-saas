"""Password hashing (Argon2id) and access tokens (JWT)."""

import secrets
import uuid
from datetime import UTC, datetime, timedelta

import argon2
import jwt

from app.domain.errors import AuthenticationError

_ACCESS_TOKEN_TYPE = "access"
_REQUIRED_CLAIMS = ["sub", "iat", "exp", "type"]


class PasswordHasher:
    """Argon2id with the argon2-cffi defaults (RFC 9106 low-memory profile)."""

    def __init__(self) -> None:
        self._hasher = argon2.PasswordHasher(type=argon2.Type.ID)
        # Hash of a random password nobody knows, verified against when a login email is
        # unknown, so response time does not reveal which emails are registered.
        self._dummy_hash = self._hasher.hash(secrets.token_urlsafe(32))

    def hash(self, password: str) -> str:
        return self._hasher.hash(password)

    def verify(self, password_hash: str, password: str) -> bool:
        try:
            return self._hasher.verify(password_hash, password)
        except (argon2.exceptions.VerificationError, argon2.exceptions.InvalidHashError):
            return False

    def verify_dummy(self, password: str) -> bool:
        """Spend the same time as a real verification; always False."""
        self.verify(self._dummy_hash, password)
        return False


class AccessTokenCodec:
    """Issues and verifies short-lived JWT access tokens.

    Claims: `sub` (user id), `iat`, `exp`, `type="access"`.
    """

    def __init__(self, *, secret: str, algorithm: str, ttl: timedelta) -> None:
        self._secret = secret
        self._algorithm = algorithm
        self.ttl = ttl

    def issue(self, user_id: uuid.UUID, now: datetime | None = None) -> str:
        issued_at = now or datetime.now(UTC)
        claims = {
            "sub": str(user_id),
            "iat": issued_at,
            "exp": issued_at + self.ttl,
            "type": _ACCESS_TOKEN_TYPE,
        }
        return jwt.encode(claims, self._secret, algorithm=self._algorithm)

    def verify(self, token: str) -> uuid.UUID:
        """Return the user id; raise `AuthenticationError(code="invalid_token")` otherwise."""
        try:
            claims = jwt.decode(
                token,
                self._secret,
                algorithms=[self._algorithm],
                options={"require": _REQUIRED_CLAIMS},
            )
            if claims["type"] != _ACCESS_TOKEN_TYPE:
                raise ValueError("not an access token")
            return uuid.UUID(claims["sub"])
        except (jwt.PyJWTError, ValueError, TypeError) as exc:
            raise AuthenticationError("Invalid or expired token.", code="invalid_token") from exc
