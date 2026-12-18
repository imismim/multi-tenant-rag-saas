"""Domain exceptions. Mapped to HTTP responses in one place: `app/api/errors.py`.

`code` is a stable, machine-readable snake_case identifier sent to clients;
`message` is human-readable text. Neither may contain secrets or user data.
"""

from typing import ClassVar


class DomainError(Exception):
    default_code: ClassVar[str] = "error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code


class AuthenticationError(DomainError):
    """Credentials or token are missing, wrong, expired or revoked."""

    default_code = "invalid_credentials"


class ConflictError(DomainError):
    """The request conflicts with existing state (e.g. an email already registered)."""

    default_code = "conflict"


class InvalidInputError(DomainError):
    """Input is well-formed but breaks a business rule (e.g. password policy)."""

    default_code = "validation_error"
