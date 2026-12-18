"""Ports: Protocols that services depend on. Concrete adapters live in `app/adapters/`."""

import uuid
from typing import Protocol

from app.domain.entities import RefreshTokenRecord


class RefreshTokenStore(Protocol):
    """Server-side state of refresh tokens. Keys are SHA-256 hashes, never raw tokens.

    Entries expire after the refresh token TTL, which the adapter owns.
    """

    async def add(self, token_hash: str, record: RefreshTokenRecord) -> None:
        """Store an active token and add it to its family."""
        ...

    async def get(self, token_hash: str) -> RefreshTokenRecord | None:
        """Return the active token's record without consuming it."""
        ...

    async def consume(self, token_hash: str) -> RefreshTokenRecord | None:
        """Atomically remove an active token and remember it as used.

        Returns None if the token is not active; of two concurrent calls for the same
        hash, at most one gets the record.
        """
        ...

    async def get_used_family(self, token_hash: str) -> uuid.UUID | None:
        """Return the family of a token that was already consumed, if remembered."""
        ...

    async def revoke_family(self, family_id: uuid.UUID) -> None:
        """Remove every active token of the family."""
        ...
