"""In-memory fakes for the ports in `app/domain/ports.py`. No network, no Docker."""

import uuid
from collections.abc import AsyncIterator

from app.domain.entities import RefreshTokenRecord
from app.domain.errors import NotFoundError


class FakeRefreshTokenStore:
    """Same observable behavior as the Redis adapter, minus expiry."""

    def __init__(self) -> None:
        self.active: dict[str, RefreshTokenRecord] = {}
        self.used: dict[str, uuid.UUID] = {}
        self.families: dict[uuid.UUID, set[str]] = {}

    async def add(self, token_hash: str, record: RefreshTokenRecord) -> None:
        self.active[token_hash] = record
        self.families.setdefault(record.family_id, set()).add(token_hash)

    async def get(self, token_hash: str) -> RefreshTokenRecord | None:
        return self.active.get(token_hash)

    async def consume(self, token_hash: str) -> RefreshTokenRecord | None:
        record = self.active.pop(token_hash, None)
        if record is not None:
            self.used[token_hash] = record.family_id
        return record

    async def get_used_family(self, token_hash: str) -> uuid.UUID | None:
        return self.used.get(token_hash)

    async def revoke_family(self, family_id: uuid.UUID) -> None:
        for token_hash in self.families.pop(family_id, set()):
            self.active.pop(token_hash, None)


class FakeFileStorage:
    """Files in a dict.

    Unlike the local adapter, `save` is not atomic: bytes appear under the key as they
    arrive, so tests prove that services remove what was stored on failure themselves.
    """

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    async def save(self, key: str, chunks: AsyncIterator[bytes]) -> None:
        self.files[key] = b""
        async for chunk in chunks:
            self.files[key] += chunk

    async def open(self, key: str) -> AsyncIterator[bytes]:
        if key not in self.files:
            raise NotFoundError("File not found.")
        yield self.files[key]

    async def delete(self, key: str) -> None:
        self.files.pop(key, None)
