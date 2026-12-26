import hashlib
import secrets
import uuid
from dataclasses import dataclass

from app.domain.entities import RefreshTokenRecord
from app.domain.errors import AuthenticationError
from app.domain.ports import RefreshTokenStore


@dataclass(frozen=True, slots=True)
class RotatedRefreshToken:
    user_id: uuid.UUID
    token: str


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _invalid_token() -> AuthenticationError:
    return AuthenticationError("Invalid or expired refresh token.", code="invalid_token")


class RefreshTokenService:
    """Opaque refresh tokens, rotated on every use, grouped into families.

    A family starts at login. Presenting a token that was already rotated means it
    leaked (or was replayed), so the whole family is revoked.
    """

    def __init__(self, store: RefreshTokenStore) -> None:
        self._store = store

    async def issue(self, user_id: uuid.UUID) -> str:
        """Start a new family (a login) and return its first token."""
        return await self._add(RefreshTokenRecord(user_id=user_id, family_id=uuid.uuid4()))

    async def rotate(self, token: str) -> RotatedRefreshToken:
        token_hash = _hash(token)
        record = await self._store.consume(token_hash)
        if record is None:
            reused_family = await self._store.get_used_family(token_hash)
            if reused_family is not None:
                await self._store.revoke_family(reused_family)
            raise _invalid_token()
        return RotatedRefreshToken(user_id=record.user_id, token=await self._add(record))

    async def revoke(self, token: str) -> None:
        """Revoke the token's family. Unknown tokens are ignored (no token oracle)."""
        token_hash = _hash(token)
        record = await self._store.get(token_hash)
        family_id = record.family_id if record else await self._store.get_used_family(token_hash)
        if family_id is not None:
            await self._store.revoke_family(family_id)

    async def _add(self, record: RefreshTokenRecord) -> str:
        token = secrets.token_urlsafe(32)
        await self._store.add(_hash(token), record)
        return token
