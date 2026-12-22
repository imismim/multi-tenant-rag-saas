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


class NotFoundError(DomainError):
    """The resource does not exist, or the caller may not know that it exists.

    Non-members get this for anything in a workspace, so ids cannot be probed.
    """

    default_code = "not_found"


class PermissionDeniedError(DomainError):
    """The caller is a member but their role does not allow the action."""

    default_code = "forbidden"


class ConflictError(DomainError):
    """The request conflicts with existing state (e.g. an email already registered)."""

    default_code = "conflict"


class InvalidInputError(DomainError):
    """Input is well-formed but breaks a business rule (e.g. password policy)."""

    default_code = "validation_error"


class PayloadTooLargeError(DomainError):
    """An uploaded file (or the request carrying it) exceeds the size limit."""

    default_code = "file_too_large"


class UnsupportedMediaTypeError(DomainError):
    """An uploaded file's extension is not accepted, or its content does not match it."""

    default_code = "unsupported_file_type"


class PermanentFailureError(DomainError):
    """Indexing a document failed for good: retrying cannot help.

    `message` is stored on the document for its users, so it must never contain
    document text, filenames or secrets.
    """

    default_code = "indexing_failed"


class TemporaryFailureError(DomainError):
    """A dependency (such as the embedding service) is unavailable for now; retry later."""

    default_code = "temporarily_unavailable"


class ServiceUnavailableError(DomainError):
    """A feature cannot serve requests right now (a dependency is down or not configured).

    The message is generic; the cause is logged, never returned.
    """

    default_code = "service_unavailable"
